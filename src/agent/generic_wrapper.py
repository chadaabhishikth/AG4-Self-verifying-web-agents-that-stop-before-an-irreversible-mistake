"""Reusable AgentLab GenericAgent wrapper with OpenRouter and pre-action hook support."""

from __future__ import annotations

import copy
import functools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import requests
import yaml
from agentlab.agents.generic_agent import agent_configs
from agentlab.agents.generic_agent.generic_agent import GenericAgent, GenericAgentArgs
from agentlab.llm import tracking
from agentlab.llm.chat_api import OpenAIModelArgs, OpenRouterModelArgs


@functools.lru_cache(maxsize=1)
def _safe_get_pricing_openrouter() -> dict[str, dict[str, float]]:
    """Patched OpenRouter pricing loader that skips non-scalar pricing fields."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return {}
    try:
        resp = requests.get(
            "https://openrouter.ai/api/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if resp.status_code != 200:
            return {}
        data = resp.json().get("data", [])
        pricing_map: dict[str, dict[str, float]] = {}
        for model in data:
            model_id = model.get("id")
            raw_pricing = model.get("pricing") or {}
            if not model_id or not isinstance(raw_pricing, dict):
                continue
            parsed: dict[str, float] = {}
            for k, v in raw_pricing.items():
                if isinstance(v, (int, float, str)):
                    try:
                        parsed[k] = float(v)
                    except (TypeError, ValueError):
                        continue
            pricing_map[model_id] = parsed
        return pricing_map
    except Exception:
        return {}


tracking.get_pricing_openrouter = _safe_get_pricing_openrouter


@dataclass
class AgentBuildConfig:
    """Configuration for building an AG4 GenericAgent instance."""

    provider: str = "openrouter"
    base_url: str | None = None
    model_name: str = "qwen/qwen-2.5-vl-7b-instruct"
    temperature: float = 0.0
    vision_support: bool = True
    max_total_tokens: int = 16384
    max_input_tokens: int = 12288
    max_new_tokens: int = 512
    use_screenshot: bool = True
    use_ax_tree: bool = True
    use_html: bool = False
    use_som: bool = False
    max_retry: int = 2

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AgentBuildConfig":
        """Load AgentBuildConfig from a YAML file."""
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        model_cfg = raw.get("model", {})
        obs_cfg = raw.get("observations", {})
        return cls(
            provider=str(model_cfg.get("provider", cls.provider)).lower(),
            base_url=model_cfg.get("base_url", cls.base_url),
            model_name=model_cfg.get("model_name", cls.model_name),
            temperature=float(model_cfg.get("temperature", cls.temperature)),
            vision_support=bool(model_cfg.get("vision_support", cls.vision_support)),
            max_total_tokens=int(model_cfg.get("max_total_tokens", cls.max_total_tokens)),
            max_input_tokens=int(model_cfg.get("max_input_tokens", cls.max_input_tokens)),
            max_new_tokens=int(model_cfg.get("max_new_tokens", cls.max_new_tokens)),
            use_screenshot=bool(obs_cfg.get("use_screenshot", cls.use_screenshot)),
            use_ax_tree=bool(obs_cfg.get("use_ax_tree", cls.use_ax_tree)),
            use_html=bool(obs_cfg.get("use_html", cls.use_html)),
            use_som=bool(obs_cfg.get("use_som", cls.use_som)),
        )


PreActionHook = Callable[[dict[str, Any], str, dict[str, Any]], tuple[str, dict[str, Any]]]


class InterceptedGenericAgent(GenericAgent):
    """GenericAgent subclass that exposes a pre-action hook before env.step(action)."""

    def __init__(
        self,
        *args: Any,
        pre_action_hook: PreActionHook | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.pre_action_hook = pre_action_hook

    def get_action(self, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Generate candidate action and run optional pre-action verification/logging hook."""
        action, agent_info = super().get_action(obs)
        if self.pre_action_hook is not None:
            action, agent_info = self.pre_action_hook(obs, action, agent_info)
        return action, agent_info


def build_generic_agent_args(cfg: AgentBuildConfig) -> GenericAgentArgs:
    """Construct GenericAgentArgs wired to OpenRouter or local Ollama."""
    flags = copy.deepcopy(agent_configs.FLAGS_GPT_4o_VISION)
    flags.obs.use_screenshot = cfg.use_screenshot
    flags.obs.use_ax_tree = cfg.use_ax_tree
    flags.obs.use_html = cfg.use_html
    flags.obs.use_som = cfg.use_som

    common_kwargs = {
        "model_name": cfg.model_name,
        "temperature": cfg.temperature,
        "vision_support": cfg.vision_support,
        "max_total_tokens": cfg.max_total_tokens,
        "max_input_tokens": cfg.max_input_tokens,
        "max_new_tokens": cfg.max_new_tokens,
    }

    if cfg.provider == "ollama":
        os.environ["OPENAI_BASE_URL"] = cfg.base_url or "http://localhost:11434/v1"
        os.environ.setdefault("OPENAI_API_KEY", "ollama")
        # Ensure local Ollama calls bypass corporate/system HTTP proxies
        for env_key in ("NO_PROXY", "no_proxy"):
            existing = os.environ.get(env_key, "")
            parts = [p.strip() for p in existing.split(",") if p.strip()]
            for host in ("localhost", "127.0.0.1"):
                if host not in parts:
                    parts.append(host)
            os.environ[env_key] = ",".join(parts)
        # Local Ollama models have no OpenAI/LiteLLM USD pricing entry; skip noisy lookup
        tracking.get_pricing_openai = lambda: {}
        model_args = OpenAIModelArgs(**common_kwargs)
    elif cfg.provider == "openrouter":
        model_args = OpenRouterModelArgs(**common_kwargs)
    else:
        raise ValueError(f"Unsupported model provider: {cfg.provider!r}")

    return GenericAgentArgs(
        chat_model_args=model_args,
        flags=flags,
        max_retry=cfg.max_retry,
    )


def build_agent(
    cfg: AgentBuildConfig,
    pre_action_hook: PreActionHook | None = None,
) -> InterceptedGenericAgent:
    """Instantiate an InterceptedGenericAgent ready for BrowserGym episodes."""
    agent_args = build_generic_agent_args(cfg)
    return InterceptedGenericAgent(
        chat_model_args=agent_args.chat_model_args,
        flags=agent_args.flags,
        max_retry=agent_args.max_retry,
        pre_action_hook=pre_action_hook,
    )
