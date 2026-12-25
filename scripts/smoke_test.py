"""Step 2 Smoke Test: Run 1 MiniWoB episode via BrowserGym + AgentLab + OpenRouter."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import browsergym.miniwob  # noqa: F401  # registers browsergym/miniwob.* envs
import gymnasium as gym
import yaml
from dotenv import load_dotenv

# Ensure repo root is on sys.path when invoked as `python scripts/smoke_test.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.generic_wrapper import AgentBuildConfig, build_agent
from src.utils.logger import extract_token_counts


def _ensure_miniwob_url() -> None:
    """Default MINIWOB_URL to the local miniwob-plusplus clone if unset."""
    if os.getenv("MINIWOB_URL"):
        return
    local_dir = REPO_ROOT / "data" / "raw" / "miniwob-plusplus" / "miniwob" / "html" / "miniwob"
    if local_dir.exists():
        os.environ["MINIWOB_URL"] = local_dir.as_uri().rstrip("/") + "/"


def run_smoke_test(config_path: Path, env_id: str | None = None, seed: int | None = None) -> dict:
    """Run a single BrowserGym episode and persist a compact trajectory summary."""
    load_dotenv(REPO_ROOT / ".env")
    _ensure_miniwob_url()

    with config_path.open("r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}
    smoke_cfg = raw_cfg.get("smoke_test", {})

    agent_cfg = AgentBuildConfig.from_yaml(config_path)
    if agent_cfg.provider == "openrouter" and not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your OpenRouter key, "
            "or run with --config configs/model_qwen25vl_7b_ollama.yaml for local Ollama."
        )

    target_env = env_id or smoke_cfg.get("env_id", "browsergym/miniwob.click-test")
    target_seed = seed if seed is not None else int(smoke_cfg.get("seed", 0))
    max_steps = int(smoke_cfg.get("max_steps", 10))
    headless = bool(smoke_cfg.get("headless", True))

    agent = build_agent(agent_cfg)

    env = gym.make(target_env, headless=headless)
    obs, info = env.reset(seed=target_seed)

    total_prompt_tokens = 0
    total_completion_tokens = 0
    trajectory: list[dict] = []
    reward = 0.0
    terminated = False
    truncated = False

    try:
        for step_idx in range(1, max_steps + 1):
            processed_obs = agent.obs_preprocessor(obs)
            action, agent_info = agent.get_action(processed_obs)

            p_tok, c_tok = extract_token_counts(agent_info)
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok

            obs, reward, terminated, truncated, step_info = env.step(action)
            trajectory.append(
                {
                    "step": step_idx,
                    "action": action,
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                }
            )
            if terminated or truncated:
                break
    finally:
        env.close()

    summary = {
        "task_id": target_env,
        "agent": "plain_smoke",
        "model": agent_cfg.model_name,
        "seed": target_seed,
        "success": float(reward) > 0.0,
        "reward": float(reward),
        "steps": len(trajectory),
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "trajectory": trajectory,
    }

    out_dir = REPO_ROOT / "results" / "smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "smoke_test_result.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "trajectory"}, indent=2))
    print(f"Saved full smoke-test trace to: {out_file}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1-episode BrowserGym + AgentLab smoke test.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "model_qwen25vl_7b.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument("--env-id", type=str, default=None, help="Override BrowserGym env id.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    args = parser.parse_args()
    run_smoke_test(args.config, env_id=args.env_id, seed=args.seed)


if __name__ == "__main__":
    main()
