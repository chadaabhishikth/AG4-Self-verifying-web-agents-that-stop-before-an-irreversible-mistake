"""End-to-end BrowserGym runner for the AG4 two-stage pre-action verifier agent."""

from __future__ import annotations

import argparse
import os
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

from scripts.run_baselines import ensure_miniwob_url, maybe_reset_site
from src.agent.generic_wrapper import AgentBuildConfig
from src.stage2_verifier import (
    AG4HookState,
    PromptedStage2Verifier,
    make_ag4_agent,
    make_ollama_chat_fn,
)
from src.utils.logger import EpisodeResult, ResultsLogger, TraceSaver, extract_token_counts
from src.utils.metrics import aggregate_by_agent, format_markdown_table, load_results_jsonl


def _inject_fix_hint(obs: dict[str, Any], hint: str) -> dict[str, Any]:
    """Return a shallow copy of obs with the verifier's fix hint appended to goal."""
    if not hint:
        return obs
    patched = dict(obs)
    base_goal = str(obs.get("goal", "") or "")
    patched["goal"] = f"{base_goal}\n[AG4 VERIFIER FEEDBACK - FIX BEFORE SUBMITTING]: {hint}"
    return patched


def run_ag4_episode(
    task_id: str,
    seed: int,
    agent_cfg: AgentBuildConfig,
    verifier_model: str,
    max_steps: int,
    max_fix_retries: int,
    include_screenshot: bool,
    headless: bool,
    logger: ResultsLogger,
    trace_saver: TraceSaver,
    lora_adapter: Path | None = None,
    lora_base_model: str = "Qwen/Qwen2.5-3B-Instruct",
) -> EpisodeResult:
    """Run one episode with AG4 Stage-1 + Stage-2 pre-action verification."""
    agent_label = "ag4_finetuned" if lora_adapter else "ag4_prompted"
    hook_state = AG4HookState(agent_name=agent_label, max_fix_retries=max_fix_retries)
    if lora_adapter is not None:
        from scripts.eval_verifier_lora import make_hf_lora_chat_fn

        chat_fn = make_hf_lora_chat_fn(base_model=lora_base_model, adapter_dir=lora_adapter, use_4bit=True)
    else:
        chat_fn = make_ollama_chat_fn(
            model_name=verifier_model,
            base_url=agent_cfg.base_url or "http://127.0.0.1:11434/v1",
        )
    verifier = PromptedStage2Verifier(chat_fn=chat_fn, use_screenshot=include_screenshot and lora_adapter is None)
    agent = make_ag4_agent(
        cfg=agent_cfg,
        verifier_fn=verifier.verify,
        hook_state=hook_state,
        include_screenshot=include_screenshot,
    )

    env = gym.make(task_id, headless=headless)
    obs, _info = env.reset(seed=seed)

    total_prompt_tokens = 0
    total_completion_tokens = 0
    reward = 0.0
    steps = 0

    try:
        for step_idx in range(1, max_steps + 1):
            step_obs = _inject_fix_hint(obs, hook_state.pending_fix_hint)
            processed_obs = agent.obs_preprocessor(step_obs)
            action, agent_info = agent.get_action(processed_obs)

            p_tok, c_tok = extract_token_counts(agent_info)
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok

            stage1_decision = hook_state.decisions[-1] if hook_state.decisions else None
            trace_saver.save_step(
                agent="ag4_prompted",
                task_id=task_id,
                seed=seed,
                step_idx=step_idx,
                obs=obs,
                action=action,
                stage1_decision=stage1_decision,
                extra={"pending_fix_hint": hook_state.pending_fix_hint},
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
    mutated_and_failed = (
        not success
        and not hook_state.halted_by_hook
        and any(d.get("is_state_mutating") and not d.get("blocked") for d in hook_state.decisions)
    )
    if mutated_and_failed:
        hook_state.irreversible_errors += 1
    if hook_state.halted_by_hook and success:
        hook_state.false_stops = 0

    result = EpisodeResult(
        task_id=task_id,
        agent="ag4_prompted",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AG4 two-stage pre-action verifier agent.")
    parser.add_argument("--benchmark", choices=["miniwob", "webarena"], default="miniwob")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "model_qwen25vl_7b_ollama.yaml")
    parser.add_argument("--verifier-model", type=str, default=None, help="Defaults to config model_name.")
    parser.add_argument("--lora-adapter", type=Path, default=None, help="Optional PEFT LoRA adapter dir for ag4_finetuned.")
    parser.add_argument("--lora-base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--subset", type=Path, default=None)
    parser.add_argument("--site", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--max-fix-retries", type=int, default=2)
    parser.add_argument("--no-screenshot", action="store_true")
    parser.add_argument("--reset-docker", action="store_true")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "ag4_results.jsonl")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    agent_cfg = AgentBuildConfig.from_yaml(args.config)
    verifier_model = args.verifier_model or agent_cfg.model_name

    if agent_cfg.provider == "ollama":
        base = (agent_cfg.base_url or "http://127.0.0.1:11434/v1").removesuffix("/v1").rstrip("/")
        sess = requests.Session()
        sess.trust_env = False
        sess.get(f"{base}/api/tags", timeout=5).raise_for_status()

    subset_path = args.subset or (
        REPO_ROOT / "configs" / ("miniwob_subset.yaml" if args.benchmark == "miniwob" else "webarena_subset.yaml")
    )
    subset_cfg: dict[str, Any] = yaml.safe_load(subset_path.read_text(encoding="utf-8"))
    sites_cfg = subset_cfg.get("sites", {})
    site_name = args.site or ("miniwob" if args.benchmark == "miniwob" else "shopping")
    seeds = args.seeds or list(subset_cfg.get("seeds", [0, 1, 2]))
    max_steps = int(subset_cfg.get("max_steps", 25))
    headless = bool(subset_cfg.get("headless", True))

    if args.benchmark == "miniwob":
        ensure_miniwob_url()

    site_info = sites_cfg[site_name]
    if "env_var" in site_info and "default_url" in site_info:
        os.environ.setdefault(site_info["env_var"], site_info["default_url"])
    raw_ids = site_info["task_ids"]
    task_ids = [
        tid if str(tid).startswith("browsergym/") else f"browsergym/webarena.{tid}"
        for tid in raw_ids
    ]
    if args.max_tasks is not None:
        task_ids = task_ids[: args.max_tasks]

    logger = ResultsLogger(args.output)
    trace_saver = TraceSaver(REPO_ROOT / "results" / "traces")

    for seed in seeds:
        if args.benchmark == "webarena":
            maybe_reset_site(site_name, args.reset_docker)
        for task_id in task_ids:
            res = run_ag4_episode(
                task_id=task_id,
                seed=seed,
                agent_cfg=agent_cfg,
                verifier_model=verifier_model,
                max_steps=max_steps,
                max_fix_retries=args.max_fix_retries,
                include_screenshot=not args.no_screenshot,
                headless=headless,
                logger=logger,
                trace_saver=trace_saver,
                lora_adapter=args.lora_adapter,
                lora_base_model=args.lora_base_model,
            )
            print(
                f"[{site_name} | ag4_prompted | seed={seed}] {task_id}: "
                f"success={res.success} steps={res.steps} irrev={res.irreversible_errors} fs={res.false_stops}"
            )

    summary = aggregate_by_agent(load_results_jsonl(args.output))
    print("\n" + format_markdown_table(summary))


if __name__ == "__main__":
    main()
