"""Unit tests for the end-to-end AG4 runner (scripts/run_ag4.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.run_ag4 import _inject_fix_hint, run_ag4_episode
from src.agent.generic_wrapper import AgentBuildConfig
from src.utils.logger import ResultsLogger, TraceSaver


class TestRunAG4(unittest.TestCase):
    def test_inject_fix_hint(self) -> None:
        obs = {"goal": "Buy 6 laptops"}
        self.assertEqual(_inject_fix_hint(obs, "")["goal"], "Buy 6 laptops")
        patched = _inject_fix_hint(obs, "Set Qty to 6")
        self.assertIn("Buy 6 laptops", patched["goal"])
        self.assertIn("Set Qty to 6", patched["goal"])
        self.assertEqual(obs["goal"], "Buy 6 laptops")

    def test_run_ag4_episode_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_env = MagicMock()
            fake_obs = {
                "goal": "Buy 1 laptop",
                "url": "https://shop.example.test/checkout",
                "axtree_object": {"nodes": [{"browsergym_id": "1", "role": {"value": "button"}, "name": {"value": "Place Order"}}]},
            }
            fake_env.reset.return_value = (fake_obs, {})
            fake_env.step.return_value = (fake_obs, 1.0, True, False, {})

            fake_agent = MagicMock()
            fake_agent.obs_preprocessor.side_effect = lambda o: o
            fake_agent.get_action.return_value = ("click('1')", {"stats": {"input_tokens": 25, "output_tokens": 8}})

            with patch("scripts.run_ag4.gym.make", return_value=fake_env), patch(
                "scripts.run_ag4.make_ag4_agent", return_value=fake_agent
            ), patch("scripts.run_ag4.make_ollama_chat_fn", return_value=lambda _m: {"content": '{"decision":"APPROVE","reason":"ok"}'}):
                res = run_ag4_episode(
                    task_id="browsergym/miniwob.click-test",
                    seed=0,
                    agent_cfg=AgentBuildConfig(provider="ollama"),
                    verifier_model="qwen2.5vl:3b",
                    max_steps=3,
                    max_fix_retries=2,
                    include_screenshot=False,
                    headless=True,
                    logger=ResultsLogger(Path(tmp) / "ag4.jsonl"),
                    trace_saver=TraceSaver(Path(tmp) / "traces"),
                )
            self.assertTrue(res.success)
            self.assertEqual(res.steps, 1)
            self.assertEqual(res.irreversible_errors, 0)
            self.assertEqual(res.false_stops, 0)


if __name__ == "__main__":
    unittest.main()
