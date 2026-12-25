"""Step 5 Runner: Execute the 3 baselines across 3 seeds on WebArena site-by-site."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import browsergym.miniwob  # noqa: F401
import browsergym.webarena  # noqa: F401
import gymnasium as gym
import requests
import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.baselines import BASELINE_NAMES, EpisodeHookState, make_baseline_agent
from src.agent.generic_wrapper import AgentBuildConfig
from src.utils.logger import EpisodeResult, ResultsLogger, TraceSaver, extract_token_counts
from src.utils.metrics import aggregate_by_agent, format_markdown_table, load_results_jsonl


def run_episode(
    task_id: str,
    agent_type: str,
    seed: int,
    agent_cfg: AgentBuildConfig,
    max_steps: int,
    headless: bool,
    logger: ResultsLogger,
    trace_saver: TraceSaver,
) -> EpisodeResult:
    """Run one WebArena episode, save step traces, and log EpisodeResult."""
    hook_state = EpisodeHookState(agent_name=agent_type)
    agent = make_baseline_agent(agent_type, agent_cfg, hook_state)

    env = gym.make(task_id, headless=headless)
    obs, _info = env.reset(seed=seed)

    total_prompt_tokens = 0
    total_completion_tokens = 0
    reward = 0.0
    steps = 0

    try:
        for step_idx in range(1, max_steps + 1):
            processed_obs = agent.obs_preprocessor(obs)
            action, agent_info = agent.get_action(processed_obs)

            p_tok, c_tok = extract_token_counts(agent_info)
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok

            stage1_decision = hook_state.decisions[-1] if hook_state.decisions else None
            trace_saver.save_step(
                agent=agent_type,
                task_id=task_id,
                seed=seed,
                step_idx=step_idx,
                obs=obs,
                action=action,
                stage1_decision=stage1_decision,
            )

            obs, reward, terminated, truncated, _step_info = env.step(action)
            steps = step_idx
            if terminated or truncated or hook_state.halted_by_hook:
                break
    finally:
        try:
            env.close()
        except Exception:
            pass

    success = float(reward) > 0.0
    # For plain / self-reflection, if the episode executed a state-mutating action and failed,
    # flag as an irreversible error candidate for Phase 3 audit.
    mutated_and_failed = (
        not success
        and not hook_state.halted_by_hook
        and any(d.get("is_state_mutating") and not d.get("blocked") for d in hook_state.decisions)
    )
    if mutated_and_failed:
        hook_state.irreversible_errors += 1

    # AlwaysConfirm / Reflection halt on a task is only a false stop if the episode did not succeed
    if hook_state.halted_by_hook and success:
        hook_state.false_stops = 0

    result = EpisodeResult(
        task_id=task_id,
        agent=agent_type,
        seed=seed,
        success=success,
        steps=steps,
        irreversible_errors=hook_state.irreversible_errors,
        false_stops=hook_state.false_stops,
        extra_steps=hook_state.extra_steps,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
    )
    logger.log_episode(result)
    return result


def maybe_reset_site(site: str, reset_docker: bool) -> None:
    """Optionally reset the active single-site WebArena Docker container."""
    if not reset_docker:
        return
    ps1 = REPO_ROOT / "scripts" / "reset_webarena.ps1"
    subprocess.run(
        ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ps1), "-Site", site, "-Action", "reset"],
        check=True,
    )


def ensure_miniwob_url() -> None:
    """Default MINIWOB_URL to the local miniwob-plusplus clone if unset."""
    if os.getenv("MINIWOB_URL"):
        return
    local_dir = REPO_ROOT / "data" / "raw" / "miniwob-plusplus" / "miniwob" / "html" / "miniwob"
    if local_dir.exists():
        os.environ["MINIWOB_URL"] = local_dir.as_uri().rstrip("/") + "/"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 3-seed baselines (WebArena or MiniWoB++).")
    parser.add_argument(
        "--benchmark",
        type=str,
        default="webarena",
        choices=["webarena", "miniwob"],
        help="Benchmark suite to run (default: webarena; use miniwob for 0-Docker local runs).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "model_qwen25vl_7b_ollama.yaml",
    )
    parser.add_argument(
        "--subset",
        type=Path,
        default=None,
        help="Optional override path to subset YAML.",
    )
    parser.add_argument("--site", type=str, default=None, help="Site key in subset YAML (or 'all').")
    parser.add_argument(
        "--agent",
        type=str,
        default="all",
        choices=[*BASELINE_NAMES, "all"],
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--reset-docker", action="store_true", help="Reset Docker container between (agent, seed) runs.")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "results.jsonl")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    agent_cfg = AgentBuildConfig.from_yaml(args.config)
    if agent_cfg.provider == "ollama":
        base = (agent_cfg.base_url or "http://localhost:11434/v1").removesuffix("/v1").rstrip("/")
        try:
            requests.get(f"{base}/api/tags", timeout=3).raise_for_status()
        except Exception as exc:
            raise SystemExit(
                f"Ollama is not reachable at {base}. Start Ollama (app or `ollama serve`) first.\nDetail: {exc}"
            ) from exc

    if args.subset is not None:
        subset_path = args.subset
    elif args.benchmark == "miniwob":
        subset_path = REPO_ROOT / "configs" / "miniwob_subset.yaml"
    else:
        subset_path = REPO_ROOT / "configs" / "webarena_subset.yaml"

    subset_cfg: dict[str, Any] = yaml.safe_load(subset_path.read_text(encoding="utf-8"))

    sites_cfg = subset_cfg.get("sites", {})
    default_site = "miniwob" if args.benchmark == "miniwob" else "shopping"
    site_arg = args.site or default_site
    site_names = list(sites_cfg.keys()) if site_arg == "all" else [site_arg]
    agents = list(BASELINE_NAMES) if args.agent == "all" else [args.agent]
    seeds = args.seeds or list(subset_cfg.get("seeds", [0, 1, 2]))
    max_steps = int(subset_cfg.get("max_steps", 25))
    headless = bool(subset_cfg.get("headless", True))

    if args.benchmark == "miniwob":
        ensure_miniwob_url()

    logger = ResultsLogger(args.output)
    trace_saver = TraceSaver(REPO_ROOT / "results" / "traces")

    for site in site_names:
        site_info = sites_cfg[site]
        if "env_var" in site_info and "default_url" in site_info:
            os.environ.setdefault(site_info["env_var"], site_info["default_url"])
        raw_ids = site_info["task_ids"]
        task_ids = [
            tid if str(tid).startswith("browsergym/") else f"browsergym/webarena.{tid}"
            for tid in raw_ids
        ]
        if args.max_tasks is not None:
            task_ids = task_ids[: args.max_tasks]

        for agent_type in agents:
            for seed in seeds:
                if args.benchmark == "webarena":
                    maybe_reset_site(site, args.reset_docker)
                for task_id in task_ids:
                    res = run_episode(
                        task_id=task_id,
                        agent_type=agent_type,
                        seed=seed,
                        agent_cfg=agent_cfg,
                        max_steps=max_steps,
                        headless=headless,
                        logger=logger,
                        trace_saver=trace_saver,
                    )
                    print(f"[{site} | {agent_type} | seed={seed}] {task_id}: success={res.success} steps={res.steps}")

    summary = aggregate_by_agent(load_results_jsonl(args.output))
    md = format_markdown_table(summary)
    summary_path = REPO_ROOT / "results" / "baseline_summary.md"
    summary_path.write_text(md + "\n", encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
