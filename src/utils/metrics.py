"""3-seed metrics aggregation with 95% confidence intervals for results.jsonl."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

# Two-sided 95% t-critical values by degrees of freedom (df = n - 1)
_T_CRIT_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    10: 2.228,
}


def load_results_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load episode records from a results.jsonl file."""
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mean_ci95(values: list[float]) -> tuple[float, float]:
    """Return (mean, half_width_95_ci) across seed-level values."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    mean_val = sum(values) / n
    if n == 1:
        return (mean_val, 0.0)
    var = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    se = math.sqrt(var) / math.sqrt(n)
    t_crit = _T_CRIT_95.get(n - 1, 1.96)
    return (mean_val, t_crit * se)


def aggregate_by_agent(rows: list[dict[str, Any]]) -> dict[str, dict[str, tuple[float, float]]]:
    """Aggregate per-seed metrics for each agent into mean +/- 95% CI."""
    by_agent_seed: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_agent_seed[row["agent"]][int(row["seed"])].append(row)

    summary: dict[str, dict[str, tuple[float, float]]] = {}
    for agent, seed_map in sorted(by_agent_seed.items()):
        sr_list: list[float] = []
        irr_list: list[float] = []
        fs_list: list[float] = []
        extra_list: list[float] = []
        ptok_list: list[float] = []
        ctok_list: list[float] = []

        for _seed, episodes in sorted(seed_map.items()):
            n_ep = len(episodes)
            if n_ep == 0:
                continue
            sr_list.append(100.0 * sum(1 for e in episodes if e["success"]) / n_ep)
            irr_list.append(100.0 * sum(int(e["irreversible_errors"]) for e in episodes) / n_ep)
            fs_list.append(100.0 * sum(1 for e in episodes if int(e["false_stops"]) > 0) / n_ep)
            extra_list.append(sum(int(e["extra_steps"]) for e in episodes) / n_ep)
            ptok_list.append(sum(int(e["prompt_tokens"]) for e in episodes) / n_ep)
            ctok_list.append(sum(int(e["completion_tokens"]) for e in episodes) / n_ep)

        summary[agent] = {
            "success_rate_pct": mean_ci95(sr_list),
            "irreversible_errors_per_100": mean_ci95(irr_list),
            "false_stop_rate_pct": mean_ci95(fs_list),
            "extra_steps_per_task": mean_ci95(extra_list),
            "prompt_tokens_per_task": mean_ci95(ptok_list),
            "completion_tokens_per_task": mean_ci95(ctok_list),
        }
    return summary


def format_markdown_table(summary: dict[str, dict[str, tuple[float, float]]]) -> str:
    """Format aggregated 3-seed metrics as a Markdown table."""
    headers = [
        "Agent",
        "Success (%)",
        "Irrev. Err / 100",
        "False Stop (%)",
        "Extra Steps",
        "Prompt Tok",
        "Compl. Tok",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for agent, metrics in summary.items():
        def fmt(key: str, decimals: int = 1) -> str:
            m, ci = metrics[key]
            return f"{m:.{decimals}f} ± {ci:.{decimals}f}"

        row = [
            agent,
            fmt("success_rate_pct"),
            fmt("irreversible_errors_per_100"),
            fmt("false_stop_rate_pct"),
            fmt("extra_steps_per_task", 2),
            fmt("prompt_tokens_per_task", 0),
            fmt("completion_tokens_per_task", 0),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
