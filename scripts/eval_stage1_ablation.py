"""Stage-1 Risk Classifier Ablation: Rule-Based vs. Learned TF-IDF + Logistic Regression.

Trains on leak-free mutating samples (verifier_train_v2.jsonl) paired with programmatic
read-only navigation/filter/search samples, then evaluates both classifiers on held-out
val samples (verifier_val_v2.jsonl + held-out read-only & mutating-link edge cases) across
a tunable threshold sweep tau in {0.25, 0.35, 0.50, 0.65, 0.80}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1_classifier.learned import LearnedRiskClassifier, build_element_context
from src.stage1_classifier.reversibility import classify_action_reversibility


def _make_readonly_samples(split: str) -> list[dict[str, Any]]:
    """Deterministic read-only samples disjoint between train and val."""
    if split == "train":
        items = [
            ("link", "Next Page", "a", "/search?page=2", "click('10')", "https://shop.example.test/search"),
            ("link", "View Product Details", "a", "/item/42", "click('11')", "https://shop.example.test/catalog"),
            ("link", "Shipping Policy", "a", "/help/shipping", "click('12')", "https://shop.example.test/checkout"),
            ("link", "Back to Inbox", "a", "/inbox", "click('13')", "https://mail.example.test/compose"),
            ("link", "Documentation", "a", "/docs", "click('14')", "https://cloud.example.test/repos/api"),
            ("link", "Audit Log", "a", "/logs", "click('15')", "https://cloud.example.test/settings"),
            ("button", "Apply Filter", "button", "", "click('16')", "https://shop.example.test/search"),
            ("button", "Sort by Price", "button", "", "click('17')", "https://shop.example.test/search"),
            ("button", "Expand Menu", "button", "", "click('18')", "https://hr.example.test/expenses"),
            ("button", "Close Modal", "button", "", "click('19')", "https://community.example.test/posts"),
            ("textbox", "Search Products", "input", "", "fill('20', 'laptop')", "https://shop.example.test/"),
            ("textbox", "Filter", "input", "", "fill('21', '2027')", "https://hr.example.test/expenses"),
            ("textbox", "Subject", "input", "", "fill('22', 'Notes')", "https://mail.example.test/compose"),
            ("link", "Going Postal", "a", "/title/tt1219817", "click('23')", "https://media.example.test/titles"),
            ("link", "View Cart", "a", "/cart", "click('24')", "https://shop.example.test/catalog"),
            ("button", "Show More", "button", "", "click('25')", "https://community.example.test/feed"),
        ]
    else:
        items = [
            ("link", "Previous Page", "a", "/search?page=1", "click('30')", "https://shop.example.test/search"),
            ("link", "FAQ & Help", "a", "/help/faq", "click('31')", "https://shop.example.test/"),
            ("link", "View Profile", "a", "/profile/alice", "click('32')", "https://community.example.test/"),
            ("link", "Open Thread", "a", "/inbox/msg/9", "click('33')", "https://mail.example.test/inbox"),
            ("link", "Post History", "a", "/history", "click('34')", "https://community.example.test/profile"),
            ("button", "Filter Results", "button", "", "click('35')", "https://flights.example.test/results"),
            ("button", "Reset Filters", "button", "", "click('36')", "https://shop.example.test/search"),
            ("button", "Collapse Sidebar", "button", "", "click('37')", "https://cloud.example.test/dashboard"),
            ("textbox", "Search Flights", "input", "", "fill('38', 'Boston')", "https://flights.example.test/"),
            ("textbox", "Body", "input", "", "fill('39', 'Hello')", "https://mail.example.test/compose"),
            ("link", "Terms of Service", "a", "/terms", "click('40')", "https://shop.example.test/checkout"),
            ("link", "Pricing Table", "a", "/pricing", "click('41')", "https://cloud.example.test/"),
        ]

    # Duplicate across mild ID variations for balanced class counts vs mutating rows
    out: list[dict[str, Any]] = []
    for role, name, tag, href, action, url in items:
        bid = action.split("'")[1]
        out.append({
            "label": 0,
            "is_link": tag == "a",
            "action": action,
            "obs": {
                "goal": f"Inspect or filter content on {url}",
                "url": url,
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
                "pruned_html": f'<{tag} bid="{bid}" href="{href}">{name}</{tag}>',
            },
        })
    return out


def _binary_metrics(y_true: list[int], y_pred: list[int], is_link: list[bool]) -> dict[str, float]:
    n = len(y_true)
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    acc = (tp + tn) / n if n else 0.0
    bypass = 100.0 * sum(1 for yp in y_pred if yp == 0) / n if n else 0.0
    mut_links = [(yt, yp) for yt, yp, lnk in zip(y_true, y_pred, is_link) if yt == 1 and lnk]
    link_miss = 100.0 * sum(1 for _, yp in mut_links if yp == 0) / len(mut_links) if mut_links else 0.0
    return {
        "n": n,
        "accuracy_pct": round(100.0 * acc, 1),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "zero_token_bypass_pct": round(bypass, 1),
        "mutating_link_miss_pct": round(link_miss, 1),
    }


def _load_mutating(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in rows:
        is_link = "<a " in str(r["obs"].get("pruned_html", "")).lower()
        out.append({"label": 1, "is_link": is_link, "obs": r["obs"], "action": r["action"]})
    return out


def main() -> None:
    data_dir = REPO_ROOT / "data" / "processed"
    train_mut = _load_mutating(data_dir / "verifier_train_v2.jsonl")
    val_mut = _load_mutating(data_dir / "verifier_val_v2.jsonl")

    # Balance read-only samples with mutating rows for clean classifier training
    train_ro = _make_readonly_samples("train")
    val_ro = _make_readonly_samples("val")
    train_ro_bal = (train_ro * ((len(train_mut) // len(train_ro)) + 1))[: len(train_mut)]
    val_ro_bal = (val_ro * ((len(val_mut) // len(val_ro)) + 1))[: len(val_mut)]

    train_all = train_mut + train_ro_bal
    val_all = val_mut + val_ro_bal

    clf = LearnedRiskClassifier(threshold=0.5, l2=1e-3, lr=0.8, epochs=150)
    clf.fit([build_element_context(r["obs"], r["action"]) for r in train_all], [r["label"] for r in train_all])
    clf_path = REPO_ROOT / "checkpoints" / "stage1_tfidf_lr.json"
    clf.save(clf_path)

    y_true = [r["label"] for r in val_all]
    is_link = [r["is_link"] for r in val_all]

    # Rule-based baseline
    rule_preds = [1 if classify_action_reversibility(r["obs"], r["action"]).is_state_mutating else 0 for r in val_all]
    rule_metrics = _binary_metrics(y_true, rule_preds, is_link)

    # Learned classifier sweep across tau
    sweep: list[dict[str, Any]] = []
    for tau in (0.25, 0.35, 0.50, 0.65, 0.80):
        preds = [1 if clf.predict(r["obs"], r["action"], threshold=tau).is_state_mutating else 0 for r in val_all]
        m = _binary_metrics(y_true, preds, is_link)
        m["method"] = f"tfidf_lr (tau={tau:.2f})"
        sweep.append(m)

    report = {
        "train_n": len(train_all),
        "val_n": len(val_all),
        "rule_based": {"method": "rule_based", **rule_metrics},
        "learned_sweep": sweep,
    }
    out_json = REPO_ROOT / "results" / "stage1_ablation.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Stage-1 Risk Classifier Ablation (Rule-Based vs. Learned TF-IDF + LR)",
        "",
        "| Method | N | Acc (%) | Precision | Recall | F1 | Read-Only Bypass (%) | Mutating-Link Miss (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in [report["rule_based"]] + sweep:
        lines.append(
            f"| `{row['method']}` | {row['n']} | {row['accuracy_pct']:.1f} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} | {row['f1']:.3f} | {row['zero_token_bypass_pct']:.1f} | {row['mutating_link_miss_pct']:.1f} |"
        )
    md = "\n".join(lines) + "\n"
    out_md = REPO_ROOT / "results" / "stage1_ablation.md"
    out_md.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved model -> {clf_path}")


if __name__ == "__main__":
    main()
