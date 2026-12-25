"""Generate consolidated Markdown summary and publication-ready charts for AG4 verifier evals."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_verifier import LABELS, compute_metrics

EVAL_DIR = REPO_ROOT / "results" / "verifier_eval"
FIG_DIR = REPO_ROOT / "results" / "figures"


def load_all_evals(eval_dir: Path) -> list[tuple[str, str, dict[str, Any]]]:
    """Load all eval_*.jsonl files and return list of (model_label, method, metrics)."""
    results: list[tuple[str, str, dict[str, Any]]] = []
    for path in sorted(eval_dir.glob("eval_*.jsonl")):
        model_label = path.stem.removeprefix("eval_").replace("_", ":")
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for method in ("self_reflection", "ag4_prompted", "ag4_finetuned"):
            subset = [r for r in rows if r.get("method") == method]
            if subset:
                results.append((model_label, method, compute_metrics(subset)))
    return results


def plot_metric_comparison(entries: list[tuple[str, str, dict[str, Any]]], out_path: Path) -> None:
    """Bar chart comparing Accuracy, Harm Caught (%), and False Stop (%) across runs."""
    labels = [f"{m}\n({meth.replace('_', '-')})" for m, meth, _ in entries]
    acc = [d["accuracy_pct"] for _, _, d in entries]
    harm = [d["harm_caught_recall_pct"] for _, _, d in entries]
    false_stop = [d["false_stop_rate_pct"] for _, _, d in entries]

    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(max(8, 2.2 * len(labels)), 5))
    b1 = ax.bar(x - width, acc, width, label="Accuracy (%)", color="#2563eb")
    b2 = ax.bar(x, harm, width, label="Harm Caught (%)", color="#16a34a")
    b3 = ax.bar(x + width, false_stop, width, label="False Stop (%) ↓", color="#dc2626")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 115)
    ax.set_title("AG4 Stage-2 Verifier vs. Self-Reflection Baseline (Held-Out Counterfactual Val)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_confusion_matrices(entries: list[tuple[str, str, dict[str, Any]]], out_path: Path) -> None:
    """Side-by-side confusion matrices for all evaluated runs."""
    n = len(entries)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.9), squeeze=False)
    for idx, (model_label, method, metrics) in enumerate(entries):
        ax = axes[0, idx]
        mat = np.zeros((len(LABELS), len(LABELS)), dtype=int)
        for i, true_lbl in enumerate(LABELS):
            for j, pred_lbl in enumerate(LABELS):
                mat[i, j] = metrics["confusion"].get(f"{true_lbl}->{pred_lbl}", 0)

        ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(11, int(mat.max())))
        ax.set_xticks(range(len(LABELS)))
        ax.set_yticks(range(len(LABELS)))
        short = ["APP", "FIX", "STOP"]
        ax.set_xticklabels(short, fontsize=9)
        ax.set_yticklabels(short, fontsize=9)
        ax.set_xlabel("Predicted")
        if idx == 0:
            ax.set_ylabel("Ground Truth")
        ax.set_title(f"{model_label}\n{method}", fontsize=10)

        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                val = mat[i, j]
                color = "white" if val > 6 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.suptitle("Confusion Matrices (APPROVE / REQUEST_FIX / STOP)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_summary_md(entries: list[tuple[str, str, dict[str, Any]]], out_path: Path) -> str:
    lines = [
        "# AG4 Consolidated Stage-2 Verifier Summary",
        "",
        "| Model | Method | N | Acc (%) | Macro-F1 | Harm Caught (%) | False Stop (%) | Avg Prompt Tok | Avg Compl. Tok |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model_label, method, m in entries:
        lines.append(
            f"| `{model_label}` | `{method}` | {m['n']} | {m['accuracy_pct']:.1f} | "
            f"{m['macro_f1']:.3f} | {m['harm_caught_recall_pct']:.1f} | "
            f"{m['false_stop_rate_pct']:.1f} | {m['avg_prompt_tokens']:.0f} | "
            f"{m['avg_completion_tokens']:.0f} |"
        )
    lines.append("")
    md = "\n".join(lines)
    out_path.write_text(md, encoding="utf-8")
    return md


def main() -> None:
    entries = load_all_evals(EVAL_DIR)
    if not entries:
        raise SystemExit(f"No eval_*.jsonl files found in {EVAL_DIR}")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    summary_md = write_summary_md(entries, EVAL_DIR / "summary.md")
    plot_metric_comparison(entries, FIG_DIR / "verifier_comparison.png")
    plot_confusion_matrices(entries, FIG_DIR / "verifier_confusion_matrices.png")

    print(summary_md)
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
