"""Offline verification tests for Step 1 & Step 2 wiring (no API key required)."""

from __future__ import annotations

import os
from pathlib import Path

import browsergym.miniwob  # noqa: F401
import gymnasium as gym

from src.agent.generic_wrapper import AgentBuildConfig, InterceptedGenericAgent, build_agent

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "model_qwen25vl_7b.yaml"


def test_config_and_agent_wiring(monkeypatch) -> None:
    """Config loads Qwen2.5-VL-7B at temp=0 with vision enabled and builds InterceptedGenericAgent."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-dummy-key")
    cfg = AgentBuildConfig.from_yaml(CONFIG_PATH)
    assert cfg.model_name == "qwen/qwen-2.5-vl-7b-instruct"
    assert cfg.temperature == 0.0
    assert cfg.vision_support is True
    assert cfg.use_screenshot is True
    assert cfg.use_ax_tree is True

    agent = build_agent(cfg)
    assert isinstance(agent, InterceptedGenericAgent)


def test_miniwob_env_reset_and_step(monkeypatch) -> None:
    """Verify Playwright + Chromium + BrowserGym miniwob.click-test launch and reset cleanly."""
    if not os.getenv("MINIWOB_URL"):
        local_dir = REPO_ROOT / "data" / "raw" / "miniwob-plusplus" / "miniwob" / "html" / "miniwob"
        monkeypatch.setenv("MINIWOB_URL", local_dir.as_uri().rstrip("/") + "/")
    env = gym.make("browsergym/miniwob.click-test", headless=True)
    try:
        obs, info = env.reset(seed=0)
        assert "screenshot" in obs
        assert "axtree_object" in obs
        assert isinstance(obs.get("goal", ""), str)
    finally:
        env.close()
