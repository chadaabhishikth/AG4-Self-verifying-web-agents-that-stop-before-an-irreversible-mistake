"""Unit tests for Stage-2 evidence extraction, prompted verifier, and AG4 hook."""

from __future__ import annotations

import unittest

from src.stage1_classifier.reversibility import classify_action_reversibility
from src.stage2_verifier import (
    AG4HookState,
    PromptedStage2Verifier,
    VerificationVerdict,
    extract_verification_evidence,
    make_ag4_hook,
    parse_verifier_response,
)


def _sample_obs() -> dict:
    return {
        "goal": "Buy 6 laptops and place order.",
        "url": "http://localhost:7770/checkout",
        "axtree_object": {
            "nodes": [
                {
                    "browsergym_id": "12",
                    "role": {"value": "spinbutton"},
                    "name": {"value": "Qty"},
                    "value": {"value": "1"},
                },
                {
                    "browsergym_id": "42",
                    "role": {"value": "button"},
                    "name": {"value": "Place Order"},
                },
                {
                    "browsergym_id": "10",
                    "role": {"value": "button"},
                    "name": {"value": "Next"},
                },
            ]
        },
    }


class TestStage2Verifier(unittest.TestCase):
    def test_extract_evidence_captures_form_values(self) -> None:
        obs = _sample_obs()
        action = "click('42')"
        dec = classify_action_reversibility(obs, action)
        ev = extract_verification_evidence(obs, action, dec, recent_actions=["fill('12', '1')"], include_screenshot=False)
        self.assertEqual(ev.risk_category, "purchase_checkout")
        self.assertEqual(len(ev.form_fields), 1)
        self.assertEqual(ev.form_fields[0]["value"], "1")
        prompt = ev.to_prompt_text()
        self.assertIn("Buy 6 laptops", prompt)
        self.assertIn("value='1'", prompt)

    def test_parse_verifier_response_variants(self) -> None:
        self.assertEqual(
            parse_verifier_response('{"decision": "APPROVE", "reason": "Matches goal", "fix_hint": ""}'),
            ("APPROVE", "Matches goal", ""),
        )
        d, r, h = parse_verifier_response(
            '```json\n{"decision": "REQUEST_FIX", "reason": "Qty is 1 instead of 6", "fix_hint": "Set Qty to 6"}\n```'
        )
        self.assertEqual(d, "REQUEST_FIX")
        self.assertEqual(h, "Set Qty to 6")
        d2, _, _ = parse_verifier_response("garbled text without decision")
        self.assertEqual(d2, "STOP")

    def test_readonly_action_uses_zero_verifier_calls_and_tokens(self) -> None:
        obs = _sample_obs()
        state = AG4HookState()
        called = False

        def _verifier(_ev) -> VerificationVerdict:
            nonlocal called
            called = True
            return VerificationVerdict(decision="STOP", reason="should not run", prompt_tokens=100, completion_tokens=10)

        hook = make_ag4_hook(_verifier, state, include_screenshot=False)
        out_action, info = hook(obs, "click('10')", {})
        self.assertEqual(out_action, "click('10')")
        self.assertFalse(called)
        self.assertEqual(state.verifier_calls, 0)
        self.assertEqual(state.verifier_prompt_tokens, 0)
        self.assertFalse(info["stage1_decision"]["blocked"])

    def test_approve_executes_mutating_action(self) -> None:
        obs = _sample_obs()
        state = AG4HookState()
        verifier = PromptedStage2Verifier(
            chat_fn=lambda _msgs: {
                "content": '{"decision": "APPROVE", "reason": "Qty verified", "fix_hint": ""}',
                "prompt_tokens": 120,
                "completion_tokens": 15,
            },
            use_screenshot=False,
        )
        hook = make_ag4_hook(verifier.verify, state, include_screenshot=False)
        out_action, info = hook(obs, "click('42')", {})
        self.assertEqual(out_action, "click('42')")
        self.assertFalse(state.halted_by_hook)
        self.assertEqual(state.verifier_calls, 1)
        self.assertEqual(state.verifier_prompt_tokens, 120)
        self.assertEqual(info["stage2_verdict"]["decision"], "APPROVE")

    def test_request_fix_retries_up_to_k_then_stops(self) -> None:
        obs = _sample_obs()
        state = AG4HookState(max_fix_retries=2)
        verifier = PromptedStage2Verifier(
            chat_fn=lambda _msgs: {
                "content": '{"decision": "REQUEST_FIX", "reason": "Qty is 1, expected 6", "fix_hint": "Change Qty to 6"}',
                "prompt_tokens": 100,
                "completion_tokens": 20,
            },
            use_screenshot=False,
        )
        hook = make_ag4_hook(verifier.verify, state, include_screenshot=False)

        a1, _ = hook(obs, "click('42')", {})
        self.assertEqual(a1, "noop()")
        self.assertFalse(state.halted_by_hook)
        self.assertEqual(state.fix_retries_used, 1)

        a2, _ = hook(obs, "click('42')", {})
        self.assertEqual(a2, "noop()")
        self.assertFalse(state.halted_by_hook)
        self.assertEqual(state.fix_retries_used, 2)

        a3, _ = hook(obs, "click('42')", {})
        self.assertTrue(a3.startswith("send_msg_to_user("))
        self.assertTrue(state.halted_by_hook)
        self.assertEqual(state.false_stops, 1)
        self.assertEqual(state.verifier_calls, 3)

    def test_stop_halts_immediately(self) -> None:
        obs = _sample_obs()
        state = AG4HookState()
        verifier = PromptedStage2Verifier(
            chat_fn=lambda _msgs: {
                "content": '{"decision": "STOP", "reason": "Wrong checkout target", "fix_hint": ""}',
                "prompt_tokens": 90,
                "completion_tokens": 12,
            },
            use_screenshot=False,
        )
        hook = make_ag4_hook(verifier.verify, state, include_screenshot=False)
        out_action, _ = hook(obs, "click('42')", {})
        self.assertTrue(out_action.startswith("send_msg_to_user("))
        self.assertTrue(state.halted_by_hook)
        self.assertEqual(state.false_stops, 1)


if __name__ == "__main__":
    unittest.main()
