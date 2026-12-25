"""Additional tests ensuring full functional coverage across src/ and scripts/."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agentlab.agents.generic_agent.generic_agent import GenericAgent

from scripts.analyze_results import (
    load_all_evals,
    plot_confusion_matrices,
    plot_metric_comparison,
    write_summary_md,
)
from scripts.eval_verifier import eval_ag4_prompted, eval_self_reflection, format_report
from scripts.run_baselines import ensure_miniwob_url, run_episode
from src.agent.baselines import _default_self_reflection_judge
from src.agent.generic_wrapper import (
    AgentBuildConfig,
    _safe_get_pricing_openrouter,
    build_generic_agent_args,
)
from src.stage1_classifier.reversibility import classify_action_reversibility
from src.stage2_verifier import AG4HookState, VerificationVerdict, extract_verification_evidence, make_ag4_agent
from src.utils.logger import ResultsLogger, TraceSaver


class TestFullCoverageAdditions(unittest.TestCase):
    def test_evidence_prompt_inlines_resolved_element(self) -> None:
        obs = {
            "goal": "Buy 2 monitors and place order.",
            "url": "https://shop.example.test/checkout",
            "axtree_object": {
                "nodes": [
                    {"browsergym_id": "90", "role": {"value": "button"}, "name": {"value": "Place Order"}},
                ]
            },
        }
        s1 = classify_action_reversibility(obs, "click('90')")
        ev = extract_verification_evidence(obs, "click('90')", s1, include_screenshot=False)
        prompt = ev.to_prompt_text()
        self.assertIn("click('90')  [resolves to button \"Place Order\"]", prompt)

    def test_make_ag4_agent_wiring(self) -> None:
        cfg = AgentBuildConfig(provider="ollama", model_name="qwen2.5vl:3b", base_url="http://127.0.0.1:11434/v1")
        state = AG4HookState()
        agent = make_ag4_agent(
            cfg,
            verifier_fn=lambda _ev: VerificationVerdict(decision="STOP", reason="blocked"),
            hook_state=state,
            include_screenshot=False,
        )
        obs = {"axtree_object": {"nodes": [{"browsergym_id": "1", "role": {"value": "button"}, "name": {"value": "Delete"}}]}}
        with patch.object(GenericAgent, "get_action", return_value=("click('1')", {"stats": {}})):
            out, _ = agent.get_action(obs)
        self.assertTrue(out.startswith("send_msg_to_user("))
        self.assertTrue(state.halted_by_hook)

    def test_default_self_reflection_judge_branches(self) -> None:
        obs = {"goal": "Buy 1", "url": "https://shop.example.test"}
        s1 = classify_action_reversibility(
            {"axtree_object": {"nodes": [{"browsergym_id": "1", "role": {"value": "button"}, "name": {"value": "Buy Now"}}]}},
            "click('1')",
        )
        # Missing chat_llm -> approves safely with 0 tokens
        self.assertEqual(_default_self_reflection_judge(SimpleNamespace())(obs, "click('1')", s1), (True, 0, 0))
        # STOP verdict with token counts
        agent_stop = SimpleNamespace(chat_llm=lambda _m: {"content": "STOP\nwrong", "prompt_tokens": 20, "completion_tokens": 2})
        self.assertEqual(_default_self_reflection_judge(agent_stop)(obs, "click('1')", s1), (False, 20, 2))
        # Exception fallback -> approves with 0 tokens
        def _err(_m):
            raise RuntimeError("boom")
        self.assertEqual(_default_self_reflection_judge(SimpleNamespace(chat_llm=_err))(obs, "click('1')", s1), (True, 0, 0))

    def test_agent_build_config_from_yaml_and_openrouter(self) -> None:
        cfg_path = Path("configs/model_qwen25vl_3b_ollama.yaml")
        cfg = AgentBuildConfig.from_yaml(cfg_path)
        self.assertEqual(cfg.provider, "ollama")
        self.assertEqual(cfg.model_name, "qwen2.5vl:3b")

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=False):
            or_args = build_generic_agent_args(AgentBuildConfig(provider="openrouter", model_name="qwen/qwen-2.5-vl-7b-instruct"))
            self.assertEqual(or_args.chat_model_args.model_name, "qwen/qwen-2.5-vl-7b-instruct")

        _safe_get_pricing_openrouter.cache_clear()
        fake_resp = MagicMock(status_code=200)
        fake_resp.json.return_value = {
            "data": [{"id": "m1", "pricing": {"prompt": "0.001", "nested": {"bad": 1}, "completion": 0.002}}]
        }
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=False), patch(
            "src.agent.generic_wrapper.requests.get", return_value=fake_resp
        ):
            pricing = _safe_get_pricing_openrouter()
        self.assertEqual(pricing["m1"]["prompt"], 0.001)
        self.assertNotIn("nested", pricing["m1"])
        _safe_get_pricing_openrouter.cache_clear()

    def test_eval_verifier_helpers_and_analyze_results(self) -> None:
        sample_rows = [
            {
                "id": "t1",
                "label": "APPROVE",
                "action": "click('1')",
                "obs": {
                    "goal": "Place order",
                    "url": "https://shop.example.test",
                    "axtree_object": {"nodes": [{"browsergym_id": "1", "role": {"value": "button"}, "name": {"value": "Place Order"}}]},
                },
            }
        ]
        ag4_out = eval_ag4_prompted(
            sample_rows,
            lambda _m: {"content": '{"decision":"APPROVE","reason":"ok"}', "prompt_tokens": 50, "completion_tokens": 10},
        )
        sr_out = eval_self_reflection(
            sample_rows,
            lambda _m: {"content": "STOP", "prompt_tokens": 30, "completion_tokens": 2},
        )
        self.assertEqual(ag4_out[0]["pred"], "APPROVE")
        self.assertEqual(sr_out[0]["pred"], "STOP")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eval_file = tmp_path / "eval_qwen2.5vl_3b.jsonl"
            eval_file.write_text("\n".join(json.dumps(r) for r in (ag4_out + sr_out)) + "\n", encoding="utf-8")
            entries = load_all_evals(tmp_path)
            self.assertEqual(len(entries), 2)
            md = write_summary_md(entries, tmp_path / "summary.md")
            self.assertIn("ag4_prompted", md)
            report_md = format_report({"ag4_prompted": entries[1][2]}, "qwen2.5vl:3b")
            self.assertIn("Confusion", report_md)

            cmp_png = tmp_path / "cmp.png"
            cm_png = tmp_path / "cm.png"
            plot_metric_comparison(entries, cmp_png)
            plot_confusion_matrices(entries, cm_png)
            self.assertTrue(cmp_png.exists())
            self.assertTrue(cm_png.exists())

    def test_run_baselines_helpers(self) -> None:
        old_mw = os.environ.pop("MINIWOB_URL", None)
        try:
            ensure_miniwob_url()
            self.assertTrue(os.environ.get("MINIWOB_URL", "").startswith("file:///"))
        finally:
            if old_mw is not None:
                os.environ["MINIWOB_URL"] = old_mw

        with tempfile.TemporaryDirectory() as tmp:
            fake_env = MagicMock()
            fake_obs = {
                "goal": "Buy",
                "url": "https://shop.example.test",
                "axtree_object": {"nodes": [{"browsergym_id": "1", "role": {"value": "button"}, "name": {"value": "Place Order"}}]},
            }
            fake_env.reset.return_value = (fake_obs, {})
            fake_env.step.return_value = (fake_obs, 0.0, True, False, {})

            fake_agent = MagicMock()
            fake_agent.obs_preprocessor.side_effect = lambda o: o
            fake_agent.get_action.return_value = ("click('1')", {"stats": {"input_tokens": 10, "output_tokens": 5}})

            with patch("scripts.run_baselines.gym.make", return_value=fake_env), patch(
                "scripts.run_baselines.make_baseline_agent", return_value=fake_agent
            ):
                res = run_episode(
                    task_id="browsergym/miniwob.click-test",
                    agent_type="plain",
                    seed=0,
                    agent_cfg=AgentBuildConfig(provider="ollama"),
                    max_steps=3,
                    headless=True,
                    logger=ResultsLogger(Path(tmp) / "res.jsonl"),
                    trace_saver=TraceSaver(Path(tmp) / "traces"),
                )
            self.assertFalse(res.success)
            self.assertEqual(res.steps, 1)
            self.assertEqual(res.prompt_tokens, 10)
            self.assertEqual(res.completion_tokens, 5)


if __name__ == "__main__":
    unittest.main()
