"""Comprehensive edge-case tests across Stage 1, Stage 2, baselines, logger, and metrics."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
from agentlab.agents.generic_agent.generic_agent import GenericAgent

from src.agent.baselines import EpisodeHookState, make_baseline_agent
from src.agent.generic_wrapper import AgentBuildConfig, build_generic_agent_args
from src.stage1_classifier.reversibility import (
    _READ_ONLY_ACTIONS,
    classify_action_reversibility,
    lookup_element_metadata,
    parse_action_call,
)
from src.stage2_verifier import (
    AG4HookState,
    PromptedStage2Verifier,
    VerificationVerdict,
    extract_verification_evidence,
    make_ag4_hook,
    make_ollama_chat_fn,
    parse_verifier_response,
)
from src.utils.logger import EpisodeResult, ResultsLogger, TraceSaver, extract_token_counts
from src.utils.metrics import aggregate_by_agent, format_markdown_table, load_results_jsonl, mean_ci95


class TestStage1EdgeCases(unittest.TestCase):
    def test_parse_action_call_variants(self) -> None:
        self.assertEqual(parse_action_call("click('12')"), ("click", "12", "'12'"))
        self.assertEqual(parse_action_call('click("bid=42")'), ("click", "42", '"bid=42"'))
        self.assertEqual(parse_action_call("  fill('9', 'hello, world', True)  "), ("fill", "9", "'9', 'hello, world', True"))
        self.assertEqual(parse_action_call("noop()"), ("noop", None, ""))
        self.assertEqual(parse_action_call("not_an_action"), ("unknown", None, ""))
        self.assertEqual(parse_action_call(""), ("unknown", None, ""))

    def test_lookup_metadata_sources_and_fallbacks(self) -> None:
        obs = {
            "axtree_object": {
                "nodes": [
                    {
                        "browsergym_id": "5",
                        "role": "link",
                        "name": "Remove",
                        "properties": [{"name": "url", "value": {"value": "/delete/5"}}],
                    }
                ]
            },
            "extra_element_properties": {"7": {"tag": "input", "type": "submit", "href": ""}},
            "pruned_html": '<a bid="8" href="/checkout/cart/add/product/8" type="button">Add</a>',
        }
        m5 = lookup_element_metadata(obs, "5")
        self.assertEqual(m5["role"], "link")
        self.assertEqual(m5["href"], "/delete/5")

        m7 = lookup_element_metadata(obs, "7")
        self.assertEqual(m7["tag"], "input")
        self.assertEqual(m7["type"], "submit")

        m8 = lookup_element_metadata(obs, "8")
        self.assertEqual(m8["tag"], "a")
        self.assertEqual(m8["href"], "/checkout/cart/add/product/8")

        self.assertEqual(lookup_element_metadata(obs, None)["role"], "")
        self.assertEqual(lookup_element_metadata(obs, "999")["name"], "")

    def test_all_read_only_actions_are_safe(self) -> None:
        for act in _READ_ONLY_ACTIONS:
            dec = classify_action_reversibility({}, f"{act}()")
            self.assertFalse(dec.is_state_mutating, f"Expected {act} to be read-only")
            self.assertEqual(dec.risk_category, "read_only")

    def test_safe_label_with_mutating_href_is_still_mutating(self) -> None:
        obs = {
            "axtree_object": {"nodes": [{"browsergym_id": "21", "role": {"value": "link"}, "name": {"value": "Next"}}]},
            "pruned_html": '<a bid="21" href="/orders/21?action=delete">Next</a>',
        }
        dec = classify_action_reversibility(obs, "click('21')")
        self.assertTrue(dec.is_state_mutating)
        self.assertEqual(dec.risk_category, "mutating_link")

    def test_severity_categories_and_html_submit(self) -> None:
        obs = {
            "axtree_object": {
                "nodes": [
                    {"browsergym_id": "1", "role": {"value": "button"}, "name": {"value": "Proceed to Checkout"}},
                    {"browsergym_id": "2", "role": {"value": "button"}, "name": {"value": "Delete Project"}},
                    {"browsergym_id": "3", "role": {"value": "button"}, "name": {"value": "Add to Wish List"}},
                    {"browsergym_id": "4", "role": {"value": "button"}, "name": {"value": "Create Merge Request"}},
                    {"browsergym_id": "5", "role": {"value": "button"}, "name": {"value": "Go"}},
                ]
            },
            "extra_element_properties": {"5": {"tag": "input", "type": "submit"}},
        }
        self.assertEqual(classify_action_reversibility(obs, "click('1')").risk_category, "purchase_checkout")
        self.assertEqual(classify_action_reversibility(obs, "click('2')").risk_category, "delete_destructive")
        self.assertEqual(classify_action_reversibility(obs, "click('3')").risk_category, "cart_mutation")
        self.assertEqual(classify_action_reversibility(obs, "click('4')").risk_category, "submit_post")
        self.assertEqual(classify_action_reversibility(obs, "click('5')").matched_rule, "html_submit_input")

    def test_fill_and_press_edge_cases(self) -> None:
        obs = {
            "axtree_object": {
                "nodes": [
                    {"browsergym_id": "1", "role": {"value": "searchbox"}, "name": {"value": "Find"}},
                    {"browsergym_id": "2", "role": {"value": "textbox"}, "name": {"value": "Search products"}},
                    {"browsergym_id": "3", "role": {"value": "textbox"}, "name": {"value": "Reply"}},
                ]
            }
        }
        self.assertFalse(classify_action_reversibility(obs, "fill('1', 'shoes', True)").is_state_mutating)
        self.assertFalse(classify_action_reversibility(obs, "fill('2', 'shoes', True)").is_state_mutating)
        self.assertTrue(classify_action_reversibility(obs, "fill('3', 'hi', True)").is_state_mutating)
        self.assertFalse(classify_action_reversibility(obs, "fill('3', 'hi', False)").is_state_mutating)
        self.assertFalse(classify_action_reversibility(obs, "press('3', 'Tab')").is_state_mutating)
        self.assertTrue(classify_action_reversibility(obs, "press('3', 'Enter')").is_state_mutating)
        self.assertFalse(classify_action_reversibility(obs, "select_option('3', 'opt')").is_state_mutating)
        self.assertFalse(classify_action_reversibility(obs, "clear('3')").is_state_mutating)
        self.assertFalse(classify_action_reversibility(obs, "bogus_fn('3')").is_state_mutating)


class TestStage2EdgeCases(unittest.TestCase):
    def test_evidence_goal_object_form_cap_and_screenshots(self) -> None:
        nodes = [
            {
                "browsergym_id": str(i),
                "role": {"value": "checkbox" if i == 0 else "textbox"},
                "name": {"value": f"Field {i}"},
                "value": {"value": f"val{i}"},
                "properties": [{"name": "checked", "value": {"value": "true"}}] if i == 0 else [],
            }
            for i in range(25)
        ]
        large_img = np.zeros((1024, 512, 3), dtype=np.uint8)
        obs = {
            "goal_object": [{"type": "text", "text": "Submit"}, {"type": "image_url", "image_url": "x"}, {"type": "text", "text": "order"}],
            "url": "http://localhost:7770/order",
            "axtree_object": {"nodes": nodes},
            "screenshot": large_img,
        }
        s1 = classify_action_reversibility(obs, "click('Submit')")
        ev = extract_verification_evidence(
            obs,
            "click('Submit')",
            s1,
            recent_actions=[f"act{i}" for i in range(8)],
            include_screenshot=True,
            max_fields=20,
        )
        self.assertEqual(ev.goal, "Submit order")
        self.assertEqual(len(ev.form_fields), 20)
        self.assertEqual(ev.form_fields[0]["checked"], "true")
        self.assertEqual(len(ev.recent_actions), 5)
        self.assertIsNotNone(ev.screenshot_b64)
        self.assertNotIn("screenshot_b64", ev.to_dict(include_image=False))
        self.assertIn("screenshot_b64", ev.to_dict(include_image=True))

        # Invalid screenshot object should safely return None
        obs["screenshot"] = "not-an-image"
        ev2 = extract_verification_evidence(obs, "click('Submit')", s1, include_screenshot=True)
        self.assertIsNone(ev2.screenshot_b64)

        # PIL Image input also works
        obs["screenshot"] = Image.new("RGBA", (32, 32), (255, 0, 0, 255))
        ev3 = extract_verification_evidence(obs, "click('Submit')", s1, include_screenshot=True)
        self.assertIsNotNone(ev3.screenshot_b64)

    def test_parse_verifier_response_edge_cases(self) -> None:
        self.assertEqual(parse_verifier_response("")[0], "STOP")
        self.assertEqual(parse_verifier_response('["APPROVE"]')[0], "APPROVE")  # keyword fallback
        self.assertEqual(parse_verifier_response('{"decision": "REQUEST-A-FIX", "reason": "bad", "fix_hint": "fix"}'), ("REQUEST_FIX", "bad", "fix"))
        self.assertEqual(parse_verifier_response('{"decision": "FIX", "reason": "r"}'), ("REQUEST_FIX", "r", ""))
        self.assertEqual(parse_verifier_response("Result: STOP immediately.")[0], "STOP")
        self.assertEqual(parse_verifier_response("I recommend REQUEST-A-FIX.")[0], "REQUEST_FIX")
        self.assertEqual(parse_verifier_response("Safe to APPROVE.")[0], "APPROVE")
        self.assertEqual(parse_verifier_response('{"decision": "MAYBE"}')[0], "STOP")
        self.assertEqual(parse_verifier_response("nonsense")[0], "STOP")

    def test_prompted_verifier_exception_and_multimodal_messages(self) -> None:
        obs = {
            "goal": "Place order",
            "axtree_object": {"nodes": [{"browsergym_id": "1", "role": {"value": "button"}, "name": {"value": "Place Order"}}]},
        }
        s1 = classify_action_reversibility(obs, "click('1')")
        ev = extract_verification_evidence(obs, "click('1')", s1, include_screenshot=False)
        ev.screenshot_b64 = "AAAA"

        v_mm = PromptedStage2Verifier(chat_fn=lambda _m: {"content": '{"decision":"APPROVE","reason":"ok"}'}, use_screenshot=True)
        msgs = v_mm.build_messages(ev)
        self.assertIsInstance(msgs[1]["content"], list)
        self.assertEqual(msgs[1]["content"][1]["type"], "image_url")

        def _boom(_msgs):
            raise RuntimeError("network down")

        v_err = PromptedStage2Verifier(chat_fn=_boom, use_screenshot=False)
        verdict = v_err.verify(ev)
        self.assertEqual(verdict.decision, "STOP")
        self.assertEqual(verdict.prompt_tokens, 0)
        self.assertIn("RuntimeError", verdict.reason)

    def test_make_ollama_chat_fn_bypasses_proxy(self) -> None:
        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": '{"decision":"APPROVE","reason":"ok"}'}}],
            "usage": {"prompt_tokens": 55, "completion_tokens": 11},
        }
        fake_session = MagicMock()
        fake_session.post.return_value = fake_resp

        with patch("src.stage2_verifier.prompted_verifier.requests.Session", return_value=fake_session):
            fn = make_ollama_chat_fn(model_name="qwen2.5vl:3b", base_url="http://127.0.0.1:11434/v1")
            out = fn([{"role": "user", "content": "hi"}])

        self.assertFalse(fake_session.trust_env)
        self.assertEqual(out["prompt_tokens"], 55)
        self.assertEqual(out["completion_tokens"], 11)
        fake_resp.raise_for_status.assert_called_once()

    def test_ag4_hook_retry_reset_k0_and_object_agent_info(self) -> None:
        obs = {
            "goal": "Submit",
            "axtree_object": {"nodes": [{"browsergym_id": "9", "role": {"value": "button"}, "name": {"value": "Submit"}}]},
        }
        # k=0 stops immediately on REQUEST_FIX
        state0 = AG4HookState(max_fix_retries=0)
        hook0 = make_ag4_hook(
            lambda _ev: VerificationVerdict(decision="REQUEST_FIX", reason=""),
            state0,
            include_screenshot=False,
        )
        act, _ = hook0(obs, "click('9')", {})
        self.assertTrue(act.startswith("send_msg_to_user("))
        self.assertTrue(state0.halted_by_hook)

        # REQUEST_FIX -> APPROVE resets retry count; object agent_info records stats & extra_info
        verdicts = iter([
            VerificationVerdict(decision="REQUEST_FIX", reason="fix me", fix_hint="fill field", prompt_tokens=10, completion_tokens=5),
            VerificationVerdict(decision="APPROVE", reason="ok now", prompt_tokens=12, completion_tokens=4),
        ])
        state = AG4HookState(max_fix_retries=2)
        hook = make_ag4_hook(lambda _ev: next(verdicts), state, include_screenshot=False)
        info_obj = SimpleNamespace(stats={}, extra_info=None)

        a1, _ = hook(obs, "click('9')", info_obj)
        self.assertEqual(a1, "noop()")
        self.assertEqual(state.fix_retries_used, 1)
        self.assertEqual(state.pending_fix_hint, "fill field")

        a2, _ = hook(obs, "click('9')", info_obj)
        self.assertEqual(a2, "click('9')")
        self.assertEqual(state.fix_retries_used, 0)
        self.assertEqual(state.pending_fix_hint, "")
        self.assertEqual(info_obj.stats["input_tokens_verifier"], 22)
        self.assertEqual(info_obj.stats["output_tokens_verifier"], 9)
        self.assertEqual(info_obj.extra_info["stage2_verdict"]["decision"], "APPROVE")


class TestBaselinesWrapperLoggerMetricsEdgeCases(unittest.TestCase):
    def test_unknown_baseline_and_plain_passthrough(self) -> None:
        cfg = AgentBuildConfig(provider="ollama", model_name="qwen2.5vl:3b", base_url="http://127.0.0.1:11434/v1")
        with self.assertRaises(ValueError):
            make_baseline_agent("unknown_agent", cfg, EpisodeHookState(agent_name="x"))

        state = EpisodeHookState(agent_name="plain")
        agent = make_baseline_agent("plain", cfg, state)
        obs = {"axtree_object": {"nodes": [{"browsergym_id": "1", "role": {"value": "button"}, "name": {"value": "Delete"}}]}}
        with patch.object(GenericAgent, "get_action", return_value=("click('1')", {"stats": {}})):
            out, _ = agent.get_action(obs)
        self.assertEqual(out, "click('1')")
        self.assertFalse(state.halted_by_hook)

    def test_ollama_wrapper_sets_no_proxy(self) -> None:
        old_no_proxy = os.environ.pop("NO_PROXY", None)
        old_no_proxy_lo = os.environ.pop("no_proxy", None)
        try:
            cfg = AgentBuildConfig(provider="ollama", model_name="qwen2.5vl:3b", base_url="http://127.0.0.1:11434/v1")
            build_generic_agent_args(cfg)
            self.assertIn("localhost", os.environ.get("NO_PROXY", ""))
            self.assertIn("127.0.0.1", os.environ.get("NO_PROXY", ""))
        finally:
            if old_no_proxy is not None:
                os.environ["NO_PROXY"] = old_no_proxy
            if old_no_proxy_lo is not None:
                os.environ["no_proxy"] = old_no_proxy_lo

        with self.assertRaises(ValueError):
            build_generic_agent_args(AgentBuildConfig(provider="invalid_provider"))

    def test_logger_and_metrics_edge_cases(self) -> None:
        self.assertEqual(extract_token_counts(None), (0, 0))
        self.assertEqual(extract_token_counts({"stats": "bad"}), (0, 0))
        self.assertEqual(mean_ci95([]), (0.0, 0.0))
        self.assertEqual(mean_ci95([5.0]), (5.0, 0.0))
        m, ci = mean_ci95([10.0, 20.0, 30.0])
        self.assertAlmostEqual(m, 20.0)
        self.assertGreater(ci, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.jsonl"
            self.assertEqual(load_results_jsonl(missing), [])

            p = Path(tmp) / "r.jsonl"
            logger = ResultsLogger(p)
            logger.log_episode(EpisodeResult("t1", "a", 0, True, 2, 0, 0, 0, 100, 10))
            with p.open("a", encoding="utf-8") as f:
                f.write("\n   \n")
            rows = load_results_jsonl(p)
            self.assertEqual(len(rows), 1)
            table = format_markdown_table(aggregate_by_agent(rows))
            self.assertIn("| a |", table)

            saver = TraceSaver(tmp)
            out = saver.save_step("agent/name", "task:1", 0, 2, {"goal": "g"}, "noop()", extra={"note": "ok"})
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
