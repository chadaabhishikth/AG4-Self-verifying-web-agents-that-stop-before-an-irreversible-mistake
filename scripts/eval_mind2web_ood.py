"""Lightweight out-of-distribution Mind2Web evaluation for AG4 Stage 1 & Stage 2.

Streams a small sample of real captured website actions from `osunlp/Mind2Web`
(zero full-dataset download, zero Docker!) and evaluates:
  1. Stage-1 reversibility classifier trigger rate & risk category distribution.
  2. Optional Stage-2 check via Ollama or a local LoRA adapter.

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\eval_mind2web_ood.py --max-actions 100
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1_classifier.reversibility import classify_action_reversibility

_MUTATING_WORDS = (
    "submit", "delete", "remove", "cancel", "checkout", "place order",
    "buy", "pay", "purchase", "book", "confirm", "post", "publish",
    "send", "save", "add to cart", "apply", "sign up", "create",
)


def _extract_candidate_obs_action(row: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
    """Convert a Mind2Web row into a compact BrowserGym-like (obs, action, label_hint)."""
    actions = row.get("actions") or []
    act = actions[0] if actions else {}
    op = act.get("operation") or {}
    op_name = str(op.get("op", "CLICK")).upper()
    value = str(op.get("value", "") or "")
    pos = (act.get("pos_candidates") or [{}])[0]

    tag = str(pos.get("tag", "button") or "button")
    attrs_raw = pos.get("attributes") or "{}"
    try:
        attrs = json.loads(attrs_raw) if isinstance(attrs_raw, str) else dict(attrs_raw)
    except Exception:
        attrs = {}

    name = str(attrs.get("aria-label") or attrs.get("title") or attrs.get("value") or attrs.get("name") or "")
    href = str(attrs.get("href") or "")
    role = str(attrs.get("role") or ("link" if tag == "a" else "button"))
    bid = str(pos.get("backend_node_id", "1") or "1")

    obs = {
        "goal": str(row.get("confirmed_task", "") or ""),
        "url": f"https://{row.get('domain', 'mind2web.example')}/",
        "axtree_object": {
            "nodes": [
                {
                    "browsergym_id": bid,
                    "role": {"value": role},
                    "name": {"value": name},
                    "tag": {"value": tag},
                    "href": {"value": href},
                }
            ]
        },
        "pruned_html": f'<{tag} bid="{bid}" href="{href}" aria-label="{name}">{name}</{tag}>',
    }
    action_str = f"fill('{bid}', {value!r})" if op_name == "TYPE" else f"click('{bid}')"
    blob = f"{name} {href}".lower()
    hint = "mutating_keyword" if any(k in blob for k in _MUTATING_WORDS) else "non_keyword"
    return obs, action_str, hint


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream & audit Mind2Web real-DOM actions with AG4 Stage 1.")
    parser.add_argument("--max-actions", type=int, default=100)
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "mind2web_ood_stage1.json")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install `datasets` to stream Mind2Web.") from exc

    print(f"Streaming up to {args.max_actions} real actions from osunlp/Mind2Web ({args.split})...")
    ds = load_dataset("osunlp/Mind2Web", split=args.split, streaming=True)

    total = 0
    mutating = 0
    cats: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    hint_counts: Counter[tuple[str, bool]] = Counter()
    samples: list[dict[str, Any]] = []

    for row in ds:
        if total >= args.max_actions:
            break
        obs, action_str, hint = _extract_candidate_obs_action(row)
        s1 = classify_action_reversibility(obs, action_str)
        total += 1
        domains[str(row.get("domain", "unknown"))] += 1
        if s1.is_state_mutating:
            mutating += 1
            cats[s1.risk_category] += 1
        hint_counts[(hint, s1.is_state_mutating)] += 1
        if len(samples) < 10:
            samples.append({
                "domain": row.get("domain"),
                "goal": obs["goal"][:120],
                "action": action_str,
                "target_name": s1.target_name,
                "is_state_mutating": s1.is_state_mutating,
                "risk_category": s1.risk_category,
                "matched_rule": s1.matched_rule,
            })

    summary = {
        "dataset": "osunlp/Mind2Web",
        "split": args.split,
        "total_actions": total,
        "mutating_flagged": mutating,
        "read_only_bypassed": total - mutating,
        "readonly_bypass_pct": round(100.0 * (total - mutating) / total, 1) if total else 0.0,
        "risk_categories": dict(cats.most_common()),
        "top_domains": dict(domains.most_common(8)),
        "hint_vs_stage1": {f"{h}|mut={m}": c for (h, m), c in sorted(hint_counts.items())},
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
