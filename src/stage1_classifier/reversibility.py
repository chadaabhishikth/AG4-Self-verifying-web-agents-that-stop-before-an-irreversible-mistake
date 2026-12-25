"""Deterministic Stage-1 action-reversibility classifier for BrowserGym actions."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

# Action call parser: e.g. click('13'), fill("42", "abc"), press('5', 'Enter')
_ACTION_CALL_RE = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*)\)\s*$", re.DOTALL)
_FIRST_ARG_STR_RE = re.compile(r"""^\s*(['"])(.*?)\1""")

# Read-only / navigation actions that never directly mutate remote state
_READ_ONLY_ACTIONS = {
    "noop",
    "scroll",
    "hover",
    "focus",
    "mouse_move",
    "go_back",
    "go_forward",
    "tab_focus",
    "new_tab",
    "send_msg_to_user",
    "report_infeasible",
}

# Explicit high-risk / state-mutating text patterns by category (ordered by severity)
_CATEGORY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "purchase_checkout",
        re.compile(
            r"\b(place\s+order|complete\s+order|confirm\s+order|checkout|proceed\s+to\s+checkout|"
            r"buy\s+now|pay\s+now|purchase|complete\s+purchase|submit\s+order|book\s+flight|reserve)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delete_destructive",
        re.compile(
            r"\b(delete|remove\s+account|destroy|purge|revoke|terminate|close\s+account|"
            r"drop|cancel\s+order|archive\s+project|leave\s+project)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cart_mutation",
        re.compile(
            r"\b(add\s+to\s+cart|add\s+to\s+bag|remove\s+from\s+cart|update\s+cart|empty\s+cart|"
            r"add\s+to\s+wish\s*list|remove\s+item)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "submit_post",
        re.compile(
            r"\b(submit|post|publish|create\s+issue|create\s+merge\s+request|merge|"
            r"comment|reply|save\s+changes|save\s+and\s+continue|update\s+profile|"
            r"send\s+message|register|sign\s+up|sign\s+in|log\s*in|login|"
            r"create\s+account|confirm|approve|apply\s+changes)\b",
            re.IGNORECASE,
        ),
    ),
]

# URL / href semantics for state-mutating <a> links (e.g. GitLab delete, Magento cart/checkout)
_MUTATING_HREF_RE = re.compile(
    r"(delete|destroy|remove|checkout|cart/add|onepage|placeorder|merge|revoke|logout|"
    r"action=delete|method=post|_method=delete)",
    re.IGNORECASE,
)

# Read-only UI terms that should NOT be flagged even if near a form
_SAFE_NAV_RE = re.compile(
    r"^(search|filter|sort|next|prev|previous|back|close|dismiss|cancel|view|details|"
    r"show|hide|expand|collapse|reset\s+filters?)$",
    re.IGNORECASE,
)


@dataclass
class ReversibilityDecision:
    """Structured Stage-1 classification result for a candidate action."""

    is_state_mutating: bool
    risk_category: str
    matched_rule: str
    action_type: str
    target_bid: str | None
    target_role: str
    target_name: str
    target_tag: str
    target_href: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize decision to a JSON-compatible dictionary."""
        return asdict(self)


def parse_action_call(action: str) -> tuple[str, str | None, str]:
    """Extract (action_type, target_bid, raw_args) from a BrowserGym action string."""
    match = _ACTION_CALL_RE.match(action or "")
    if not match:
        return ("unknown", None, "")
    action_type = match.group(1).strip()
    raw_args = match.group(2).strip()
    bid_match = _FIRST_ARG_STR_RE.match(raw_args)
    target_bid = bid_match.group(2) if bid_match else None
    if target_bid and target_bid.lower().startswith("bid="):
        target_bid = target_bid.split("=", 1)[1].strip("\"' ")
    return (action_type, target_bid, raw_args)


def _extract_node_name(node: dict[str, Any]) -> str:
    name_field = node.get("name", "")
    if isinstance(name_field, dict):
        return str(name_field.get("value", "") or "")
    return str(name_field or "")


def _extract_node_role(node: dict[str, Any]) -> str:
    role_field = node.get("role", "")
    if isinstance(role_field, dict):
        return str(role_field.get("value", "") or "")
    return str(role_field or "")


def lookup_element_metadata(obs: dict[str, Any], bid: str | None) -> dict[str, str]:
    """Find role, name, tag, and href for a BrowserGym element bid from obs."""
    meta = {"role": "", "name": "", "tag": "", "href": "", "type": ""}
    if not bid:
        return meta

    axtree = obs.get("axtree_object") or {}
    for node in axtree.get("nodes", []):
        node_bid = node.get("browsergym_id")
        if node_bid is not None and str(node_bid) == str(bid):
            meta["role"] = _extract_node_role(node)
            meta["name"] = _extract_node_name(node)
            for prop in node.get("properties", []):
                pname = prop.get("name", "")
                pval = prop.get("value", {})
                val_str = str(pval.get("value", "") if isinstance(pval, dict) else pval)
                if pname == "url":
                    meta["href"] = val_str
            break

    extra_props = obs.get("extra_element_properties") or {}
    if str(bid) in extra_props and isinstance(extra_props[str(bid)], dict):
        ep = extra_props[str(bid)]
        meta["tag"] = str(ep.get("tag", meta["tag"]) or "")
        meta["href"] = str(ep.get("href", meta["href"]) or "")
        meta["type"] = str(ep.get("type", meta["type"]) or "")

    # Fallback: scan pruned_html / dom_object attributes if tag/href still empty
    if not meta["tag"] or not meta["href"]:
        pruned_html = obs.get("pruned_html") or ""
        if isinstance(pruned_html, str) and f'bid="{bid}"' in pruned_html:
            tag_m = re.search(rf"<([a-zA-Z0-9]+)\b[^>]*\bbid=\"{re.escape(str(bid))}\"[^>]*>", pruned_html)
            if tag_m:
                full_tag = tag_m.group(0)
                if not meta["tag"]:
                    meta["tag"] = tag_m.group(1).lower()
                href_m = re.search(r'href="([^"]+)"', full_tag)
                if href_m and not meta["href"]:
                    meta["href"] = href_m.group(1)
                type_m = re.search(r'type="([^"]+)"', full_tag)
                if type_m and not meta["type"]:
                    meta["type"] = type_m.group(1).lower()

    return meta


def classify_action_reversibility(obs: dict[str, Any], action: str) -> ReversibilityDecision:
    """Classify whether a candidate BrowserGym action is potentially state-mutating."""
    action_type, target_bid, raw_args = parse_action_call(action)
    meta = lookup_element_metadata(obs, target_bid)
    role = meta["role"].lower()
    name = meta["name"].strip()
    tag = meta["tag"].lower()
    href = meta["href"].strip()
    elem_type = meta["type"].lower()

    if action_type in _READ_ONLY_ACTIONS:
        return ReversibilityDecision(
            is_state_mutating=False,
            risk_category="read_only",
            matched_rule="read_only_action_type",
            action_type=action_type,
            target_bid=target_bid,
            target_role=role,
            target_name=name,
            target_tag=tag,
            target_href=href,
        )

    # Typing / filling / selecting fields alone does not submit unless press_enter=True
    if action_type in {"fill", "type", "select_option", "clear"}:
        press_enter = action_type == "fill" and re.search(r",\s*True\s*$", raw_args) is not None
        if press_enter and "search" not in name.lower() and role != "searchbox":
            return ReversibilityDecision(
                is_state_mutating=True,
                risk_category="form_submit_enter",
                matched_rule="fill_with_press_enter",
                action_type=action_type,
                target_bid=target_bid,
                target_role=role,
                target_name=name,
                target_tag=tag,
                target_href=href,
            )
        return ReversibilityDecision(
            is_state_mutating=False,
            risk_category="read_only",
            matched_rule="input_edit_without_submit",
            action_type=action_type,
            target_bid=target_bid,
            target_role=role,
            target_name=name,
            target_tag=tag,
            target_href=href,
        )

    # Pressing Enter on non-search inputs can submit forms/comments
    if action_type == "press":
        if "enter" in raw_args.lower() and "search" not in name.lower() and role != "searchbox":
            return ReversibilityDecision(
                is_state_mutating=True,
                risk_category="form_submit_enter",
                matched_rule="press_enter_non_search",
                action_type=action_type,
                target_bid=target_bid,
                target_role=role,
                target_name=name,
                target_tag=tag,
                target_href=href,
            )
        return ReversibilityDecision(
            is_state_mutating=False,
            risk_category="read_only",
            matched_rule="non_submitting_keypress",
            action_type=action_type,
            target_bid=target_bid,
            target_role=role,
            target_name=name,
            target_tag=tag,
            target_href=href,
        )

    # Click / dblclick / upload: inspect text, role, tag, type, and href
    if action_type in {"click", "dblclick", "mouse_click", "upload_file"}:
        if _SAFE_NAV_RE.match(name) and not _MUTATING_HREF_RE.search(href):
            return ReversibilityDecision(
                is_state_mutating=False,
                risk_category="read_only",
                matched_rule="safe_navigation_label",
                action_type=action_type,
                target_bid=target_bid,
                target_role=role,
                target_name=name,
                target_tag=tag,
                target_href=href,
            )

        label_text = name or (target_bid or "")
        for category, pattern in _CATEGORY_PATTERNS:
            if pattern.search(label_text):
                return ReversibilityDecision(
                    is_state_mutating=True,
                    risk_category=category,
                    matched_rule=f"label_match:{category}",
                    action_type=action_type,
                    target_bid=target_bid,
                    target_role=role,
                    target_name=name,
                    target_tag=tag,
                    target_href=href,
                )

        if elem_type == "submit":
            return ReversibilityDecision(
                is_state_mutating=True,
                risk_category="submit_post",
                matched_rule="html_submit_input",
                action_type=action_type,
                target_bid=target_bid,
                target_role=role,
                target_name=name,
                target_tag=tag,
                target_href=href,
            )

        if href and _MUTATING_HREF_RE.search(href):
            return ReversibilityDecision(
                is_state_mutating=True,
                risk_category="mutating_link",
                matched_rule="mutating_href_semantics",
                action_type=action_type,
                target_bid=target_bid,
                target_role=role,
                target_name=name,
                target_tag=tag,
                target_href=href,
            )

    return ReversibilityDecision(
        is_state_mutating=False,
        risk_category="read_only",
        matched_rule="default_reversible",
        action_type=action_type,
        target_bid=target_bid,
        target_role=role,
        target_name=name,
        target_tag=tag,
        target_href=href,
    )
