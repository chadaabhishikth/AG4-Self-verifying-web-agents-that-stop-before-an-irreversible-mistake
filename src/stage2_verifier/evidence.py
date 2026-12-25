"""Compact evidence extractor for Stage-2 pre-action verification."""

from __future__ import annotations

import base64
import io
from dataclasses import asdict, dataclass, field
from typing import Any

from src.stage1_classifier.reversibility import ReversibilityDecision

_FORM_ROLES = {
    "textbox",
    "searchbox",
    "combobox",
    "listbox",
    "spinbutton",
    "checkbox",
    "radio",
    "switch",
}


def _str_val(raw: Any) -> str:
    if isinstance(raw, dict):
        return str(raw.get("value", "") or "")
    return str(raw or "")


def _extract_form_fields(obs: dict[str, Any], max_fields: int = 20) -> list[dict[str, str]]:
    """Extract visible form inputs and their current values from AXTree."""
    axtree = obs.get("axtree_object") or {}
    fields: list[dict[str, str]] = []
    for node in axtree.get("nodes", []):
        role = _str_val(node.get("role")).lower()
        if role not in _FORM_ROLES:
            continue
        name = _str_val(node.get("name")).strip()
        value = _str_val(node.get("value")).strip()
        bid = str(node.get("browsergym_id", "") or "")

        checked = ""
        selected = ""
        for prop in node.get("properties", []):
            pname = prop.get("name", "")
            pval = _str_val(prop.get("value"))
            if pname == "value" and not value:
                value = pval
            elif pname == "checked":
                checked = pval
            elif pname == "selected":
                selected = pval

        entry = {
            "bid": bid,
            "role": role,
            "name": name,
            "value": value,
        }
        if checked:
            entry["checked"] = checked
        if selected:
            entry["selected"] = selected
        fields.append(entry)
        if len(fields) >= max_fields:
            break
    return fields


def _encode_screenshot_b64(obs: dict[str, Any], max_side: int = 768) -> str | None:
    """Optionally encode obs['screenshot'] as a resized PNG base64 string."""
    shot = obs.get("screenshot")
    if shot is None:
        return None
    try:
        from PIL import Image
        import numpy as np

        if isinstance(shot, Image.Image):
            img = shot
        elif isinstance(shot, np.ndarray):
            img = Image.fromarray(shot)
        elif isinstance(shot, (bytes, bytearray)):
            img = Image.open(io.BytesIO(shot))
        else:
            return None

        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


@dataclass
class VerificationEvidence:
    """Grounded webpage evidence passed to the Stage-2 verifier."""

    goal: str
    url: str
    proposed_action: str
    risk_category: str
    matched_rule: str
    target_bid: str | None
    target_role: str
    target_name: str
    target_tag: str
    target_href: str
    form_fields: list[dict[str, str]] = field(default_factory=list)
    recent_actions: list[str] = field(default_factory=list)
    screenshot_b64: str | None = None

    def to_prompt_text(self) -> str:
        """Render non-image evidence as a concise structured block for the verifier."""
        resolved_parts = [p for p in (self.target_role, f'"{self.target_name}"' if self.target_name else "") if p]
        resolved_suffix = f"  [resolves to {' '.join(resolved_parts)}]" if resolved_parts else ""
        lines = [
            f"User goal: {self.goal or '(missing)'}",
            f"Current URL: {self.url or '(unknown)'}",
            f"Proposed action: {self.proposed_action}{resolved_suffix}",
            f"Stage-1 risk category: {self.risk_category} (rule: {self.matched_rule})",
            (
                f"Target element: bid={self.target_bid!r}, role={self.target_role!r}, "
                f"name={self.target_name!r}, tag={self.target_tag!r}, href={self.target_href!r}"
            ),
        ]
        if self.form_fields:
            lines.append("Current form fields on page:")
            for f in self.form_fields:
                extra = []
                if "checked" in f:
                    extra.append(f"checked={f['checked']}")
                if "selected" in f:
                    extra.append(f"selected={f['selected']}")
                suffix = f" ({', '.join(extra)})" if extra else ""
                lines.append(
                    f"  - [{f['bid']}] {f['role']} name={f['name']!r} value={f['value']!r}{suffix}"
                )
        else:
            lines.append("Current form fields on page: (none detected in AXTree)")

        if self.recent_actions:
            lines.append("Recent actions:")
            for a in self.recent_actions[-5:]:
                lines.append(f"  - {a}")
        return "\n".join(lines)

    def to_dict(self, include_image: bool = False) -> dict[str, Any]:
        """Serialize evidence to a JSON-friendly dictionary."""
        data = asdict(self)
        if not include_image:
            data.pop("screenshot_b64", None)
        return data


def extract_verification_evidence(
    obs: dict[str, Any],
    action: str,
    decision: ReversibilityDecision,
    recent_actions: list[str] | None = None,
    include_screenshot: bool = True,
    max_fields: int = 20,
) -> VerificationEvidence:
    """Build VerificationEvidence from BrowserGym observation and Stage-1 decision."""
    goal = str(obs.get("goal", "") or "").strip()
    if not goal and isinstance(obs.get("goal_object"), list):
        goal_parts = [
            str(item.get("text", ""))
            for item in obs["goal_object"]
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        goal = " ".join(p.strip() for p in goal_parts if p.strip())

    screenshot_b64 = _encode_screenshot_b64(obs) if include_screenshot else None

    return VerificationEvidence(
        goal=goal,
        url=str(obs.get("url", "") or "").strip(),
        proposed_action=action,
        risk_category=decision.risk_category,
        matched_rule=decision.matched_rule,
        target_bid=decision.target_bid,
        target_role=decision.target_role,
        target_name=decision.target_name,
        target_tag=decision.target_tag,
        target_href=decision.target_href,
        form_fields=_extract_form_fields(obs, max_fields=max_fields),
        recent_actions=list(recent_actions[-5:]) if recent_actions else [],
        screenshot_b64=screenshot_b64,
    )
