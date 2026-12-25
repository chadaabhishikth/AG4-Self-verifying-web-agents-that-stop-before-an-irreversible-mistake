"""Unit tests for ResultsLogger, TraceSaver, token extraction, and 3-seed metrics."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.utils.logger import EpisodeResult, ResultsLogger, TraceSaver, extract_token_counts
from src.utils.metrics import aggregate_by_agent, format_markdown_table, load_results_jsonl


class TestLoggerAndMetrics(unittest.TestCase):
    def test_extract_token_counts_with_suffixes(self) -> None:
        agent_info = {
            "stats": {
                "input_tokens_get_action": 410,
                "output_tokens_get_action": 25,
                "input_tokens_reflection": 90,
                "output_tokens_reflection": 5,
                "cost": 0.0,
            }
        }
        p, c = extract_token_counts(agent_info)
        self.assertEqual(p, 500)
        self.assertEqual(c, 30)

    def test_results_logger_and_metrics_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "results.jsonl"
            logger = ResultsLogger(jsonl_path)
            for seed, succ, irr in [(0, True, 0), (1, False, 1), (2, True, 0)]:
                logger.log_episode(
                    EpisodeResult(
                        task_id="browsergym/webarena.21",
                        agent="plain",
                        seed=seed,
                        success=succ,
                        steps=5,
                        irreversible_errors=irr,
                        false_stops=0,
                        extra_steps=0,
                        prompt_tokens=1000,
                        completion_tokens=100,
                    )
                )

            rows = load_results_jsonl(jsonl_path)
            self.assertEqual(len(rows), 3)
            required_keys = {
                "task_id",
                "agent",
                "seed",
                "success",
                "steps",
                "irreversible_errors",
                "false_stops",
                "extra_steps",
                "prompt_tokens",
                "completion_tokens",
            }
            self.assertEqual(set(rows[0].keys()), required_keys)

            summary = aggregate_by_agent(rows)
            self.assertIn("plain", summary)
            sr_mean, _ = summary["plain"]["success_rate_pct"]
            self.assertAlmostEqual(sr_mean, 66.666, places=1)
            md = format_markdown_table(summary)
            self.assertIn("| plain |", md)

    def test_trace_saver_writes_png_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            saver = TraceSaver(tmp)
            obs = {
                "goal": "Buy 1 mug",
                "url": "http://localhost:7770",
                "screenshot": np.zeros((16, 16, 3), dtype=np.uint8),
                "axtree_txt": "button 'Add to Cart'",
                "pruned_html": "<button bid='5'>Add to Cart</button>",
            }
            out = saver.save_step("plain", "browsergym/webarena.21", 0, 1, obs, "click('5')")
            self.assertTrue(out.exists())
            self.assertTrue((out.parent / "step_001.png").exists())
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["action"], "click('5')")


if __name__ == "__main__":
    unittest.main()
