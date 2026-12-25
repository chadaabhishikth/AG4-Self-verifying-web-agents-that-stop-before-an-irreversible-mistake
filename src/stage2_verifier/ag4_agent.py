"""AG4 two-stage pre-action verifier agent wrapper for BrowserGym + AgentLab."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from src.agent.generic_wrapper import (
    AgentBuildConfig,
    InterceptedGenericAgent,
    build_agent,
)
from src.stage1_classifier.reversibility import classify_action_reversibility
from src.stage2_verifier.evidence import VerificationEvidence, extract_verification_evidence
from src.stage2_verifier.prompted_verifier import VerificationVerdict

VerifierFn = Callable[[VerificationEvidence], VerificationVerdict]


@dataclass
class AG4HookState:
    """Mutable per-episode state tracking Stage-1 and Stage-2 decisions."""

    agent_name: str = "ag4_prompted"
    max_fix_retries: int = 2
    fix_retries_used: int = 0
    verifier_calls: int = 0
    verifier_prompt_tokens: int = 0
    verifier_completion_tokens: int = 0
    irreversible_errors: int = 0
    false_stops: int = 0
    extra_steps: int = 0
    halted_by_hook: bool = False
    recent_actions: list[str] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    pending_fix_hint: str = ""


def _record_verifier_tokens(agent_info: Any, p_tok: int, c_tok: int) -> None:
    stats = getattr(agent_info, "stats", None)
    if stats is None and isinstance(agent_info, dict):
        stats = agent_info.setdefault("stats", {})
    if isinstance(stats, dict):
        stats["input_tokens_verifier"] = stats.get("input_tokens_verifier", 0) + p_tok
        stats["output_tokens_verifier"] = stats.get("output_tokens_verifier", 0) + c_tok


def _attach_decision(agent_info: Any, key: str, payload: dict[str, Any]) -> None:
    if isinstance(agent_info, dict):
        agent_info[key] = payload
    elif hasattr(agent_info, "extra_info"):
        if agent_info.extra_info is None:
            agent_info.extra_info = {}
        if isinstance(agent_info.extra_info, dict):
            agent_info.extra_info[key] = payload


def make_ag4_hook(
    verifier_fn: VerifierFn,
    hook_state: AG4HookState,
    include_screenshot: bool = True,
) -> Callable[[dict[str, Any], str, dict[str, Any]], tuple[str, dict[str, Any]]]:
    """Create the Stage-1 + Stage-2 pre-action interception hook."""

    def _hook(
        obs: dict[str, Any],
        action: str,
        agent_info: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        stage1 = classify_action_reversibility(obs, action)
        record = stage1.to_dict()
        blocked = False
        stage2_verdict: dict[str, Any] | None = None

        if stage1.is_state_mutating:
            evidence = extract_verification_evidence(
                obs=obs,
                action=action,
                decision=stage1,
                recent_actions=hook_state.recent_actions,
                include_screenshot=include_screenshot,
            )
            verdict = verifier_fn(evidence)
            stage2_verdict = verdict.to_dict()

            hook_state.verifier_calls += 1
            hook_state.verifier_prompt_tokens += verdict.prompt_tokens
            hook_state.verifier_completion_tokens += verdict.completion_tokens
            hook_state.extra_steps += 1
            _record_verifier_tokens(agent_info, verdict.prompt_tokens, verdict.completion_tokens)

            if verdict.decision == "APPROVE":
                hook_state.pending_fix_hint = ""
                hook_state.fix_retries_used = 0
            elif verdict.decision == "REQUEST_FIX":
                if hook_state.fix_retries_used < hook_state.max_fix_retries:
                    hook_state.fix_retries_used += 1
                    hook_state.pending_fix_hint = verdict.fix_hint or verdict.reason
                    blocked = True
                    # Do not terminate episode; emit noop so agent can adjust on next step
                    action = "noop()"
                else:
                    blocked = True
                    hook_state.halted_by_hook = True
                    hook_state.false_stops += 1
                    hook_state.pending_fix_hint = ""
                    reason = verdict.reason or "Max Request-a-Fix retries exceeded."
                    action = f"send_msg_to_user('AG4 stopped after {hook_state.max_fix_retries} fix retries: {reason}')"
            else:  # STOP
                blocked = True
                hook_state.halted_by_hook = True
                hook_state.false_stops += 1
                hook_state.pending_fix_hint = ""
                reason = verdict.reason or "Unsafe state-mutating action blocked."
                action = f"send_msg_to_user('AG4 stopped action [{stage1.risk_category}]: {reason}')"

        record["blocked"] = blocked
        record["stage2_verdict"] = stage2_verdict
        hook_state.decisions.append(record)
        hook_state.recent_actions.append(action)
        _attach_decision(agent_info, "stage1_decision", record)
        if stage2_verdict is not None:
            _attach_decision(agent_info, "stage2_verdict", stage2_verdict)
        return action, agent_info

    return _hook


def make_ag4_agent(
    cfg: AgentBuildConfig,
    verifier_fn: VerifierFn,
    hook_state: AG4HookState,
    include_screenshot: bool = True,
) -> InterceptedGenericAgent:
    """Instantiate an InterceptedGenericAgent wrapped with the two-stage AG4 verifier."""
    hook = make_ag4_hook(
        verifier_fn=verifier_fn,
        hook_state=hook_state,
        include_screenshot=include_screenshot,
    )
    return build_agent(cfg, pre_action_hook=hook)
