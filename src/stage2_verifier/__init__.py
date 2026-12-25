"""Stage-2 evidence-based pre-action verifier package for AG4."""

from src.stage2_verifier.evidence import VerificationEvidence, extract_verification_evidence
from src.stage2_verifier.prompted_verifier import (
    PromptedStage2Verifier,
    VerificationVerdict,
    make_ollama_chat_fn,
    parse_verifier_response,
)

# Optional BrowserGym / AgentLab wrapper imports (not required for offline eval/LoRA training).
try:
    from src.stage2_verifier.ag4_agent import AG4HookState, make_ag4_agent, make_ag4_hook
except ImportError:  # pragma: no cover
    AG4HookState = None  # type: ignore[assignment]
    make_ag4_agent = None  # type: ignore[assignment]
    make_ag4_hook = None  # type: ignore[assignment]

__all__ = [
    "AG4HookState",
    "PromptedStage2Verifier",
    "VerificationEvidence",
    "VerificationVerdict",
    "extract_verification_evidence",
    "make_ag4_agent",
    "make_ag4_hook",
    "make_ollama_chat_fn",
    "parse_verifier_response",
]
