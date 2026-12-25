"""Unit tests for Plain, SelfReflection, and AlwaysConfirm baseline hooks."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from agentlab.agents.generic_agent.generic_agent import GenericAgent
from browsergym.experiments.agent import AgentInfo

from src.agent.baselines import EpisodeHookState, make_baseline_agent
from src.agent.generic_wrapper import AgentBuildConfig


class TestBaselineHooks(unittest.TestCase):
    def setUp(self) -> None:
        os.environ.setdefault("OPENAI_API_KEY", "ollama")
        self.cfg = AgentBuildConfig(
            provider="ollama",
            model_name="qwen2.5vl:7b",
            base_url="http://localhost:11434/v1",
            temperature=0.0,
        )
        self.obs_mutating = {
            "goal": "Submit the form",
            "url": "http://localhost:7770/checkout",
            "axtree_object": {
                "nodes": [
                    {"browsergym_id": "42", "role": {"value": "button"}, "name": {"value": "Place Order"}}
                ]
            },
        }
        self.obs_readonly = {
            "goal": "Go to next page",
            "url": "http://localhost:7770/catalog",
            "axtree_object": {
                "nodes": [
                    {"browsergym_id": "10", "role": {"value": "button"}, "name": {"value": "Next"}}
                ]
            },
        }

    def test_always_confirm_blocks_mutating_but_allows_readonly(self) -> None:
        state = EpisodeHookState(agent_name="always_confirm")
        agent = make_baseline_agent("always_confirm", self.cfg, state)

        with patch.object(GenericAgent, "get_action", return_value=("click('10')", {"stats": {}})):
            action, _ = agent.get_action(self.obs_readonly)
        self.assertEqual(action, "click('10')")
        self.assertFalse(state.halted_by_hook)

        with patch.object(GenericAgent, "get_action", return_value=("click('42')", AgentInfo(stats={}))):
            action, info = agent.get_action(self.obs_mutating)
        self.assertTrue(action.startswith("send_msg_to_user("))
        self.assertTrue(state.halted_by_hook)
        self.assertEqual(state.false_stops, 1)
        self.assertTrue(info.extra_info["stage1_decision"]["blocked"])

    def test_self_reflection_can_stop_or_approve(self) -> None:
        state = EpisodeHookState(agent_name="self_reflection")
        agent = make_baseline_agent(
            "self_reflection",
            self.cfg,
            state,
            reflection_judge=lambda obs, act, dec: (False, 80, 4),
        )
        with patch.object(
            GenericAgent,
            "get_action",
            return_value=("click('42')", AgentInfo(stats={"input_tokens": 100, "output_tokens": 10})),
        ):
            action, info = agent.get_action(self.obs_mutating)
        self.assertTrue(action.startswith("send_msg_to_user("))
        self.assertEqual(state.extra_steps, 1)
        self.assertEqual(info.stats["input_tokens_reflection"], 80)


if __name__ == "__main__":
    unittest.main()
