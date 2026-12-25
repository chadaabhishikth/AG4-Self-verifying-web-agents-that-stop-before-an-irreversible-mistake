"""Episode results.jsonl logger, step-by-step trace saver, and token counter."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass
class EpisodeResult:
    """Locked Phase 2/3 schema for each row in results/results.jsonl."""

    task_id: str
    agent: str
    seed: int
    success: bool
    steps: int
    irreversible_errors: int
    false_stops: int
    extra_steps: int
    prompt_tokens: int
    completion_tokens: int

    def to_json_line(self) -> str:
        """Serialize episode result to a single compact JSON line."""
        return json.dumps(asdict(self), ensure_ascii=False)


def extract_token_counts(agent_info: Any) -> tuple[int, int]:
    """Sum prompt and completion token counts from AgentLab AgentInfo or dict."""
    if agent_info is None:
        return (0, 0)
    stats = getattr(agent_info, "stats", None)
    if stats is None and hasattr(agent_info, "get"):
        stats = agent_info.get("stats")
    if not isinstance(stats, dict):
        return (0, 0)

    prompt_tokens = 0
    completion_tokens = 0
    for key, val in stats.items():
        if not isinstance(val, (int, float)):
            continue
        k = key.lower()
        if k.startswith("input_tokens") or k.startswith("n_input_tokens") or k.startswith("prompt_tokens"):
            prompt_tokens += int(val)
        elif k.startswith("output_tokens") or k.startswith("n_output_tokens") or k.startswith("completion_tokens"):
            completion_tokens += int(val)
    return (prompt_tokens, completion_tokens)


class ResultsLogger:
    """Appends EpisodeResult records to a JSONL file."""

    def __init__(self, jsonl_path: str | Path) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def log_episode(self, result: EpisodeResult) -> None:
        """Append one EpisodeResult line atomically."""
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(result.to_json_line() + "\n")


class TraceSaver:
    """Saves per-step (screenshot, axtree, dom, action, stage1_decision) traces to disk."""

    def __init__(self, traces_root: str | Path) -> None:
        self.traces_root = Path(traces_root)

    @staticmethod
    def _safe_name(value: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_")

    def episode_dir(self, agent: str, task_id: str, seed: int) -> Path:
        """Return directory path for a specific (agent, task_id, seed) episode."""
        path = (
            self.traces_root
            / self._safe_name(agent)
            / self._safe_name(task_id)
            / f"seed_{seed}"
        )
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_step(
        self,
        agent: str,
        task_id: str,
        seed: int,
        step_idx: int,
        obs: dict[str, Any],
        action: str,
        stage1_decision: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Persist step screenshot (if present) and structured metadata JSON."""
        ep_dir = self.episode_dir(agent, task_id, seed)
        step_stem = f"step_{step_idx:03d}"

        screenshot_rel = None
        screenshot = obs.get("screenshot")
        if screenshot is not None:
            img_path = ep_dir / f"{step_stem}.png"
            Image.fromarray(screenshot).save(img_path)
            screenshot_rel = img_path.name

        record = {
            "step": step_idx,
            "goal": obs.get("goal", ""),
            "url": obs.get("url", ""),
            "action": action,
            "stage1_decision": stage1_decision,
            "axtree_txt": obs.get("axtree_txt", ""),
            "pruned_html": obs.get("pruned_html", ""),
            "screenshot_file": screenshot_rel,
            "extra": extra or {},
        }
        json_path = ep_dir / f"{step_stem}.json"
        json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return json_path
