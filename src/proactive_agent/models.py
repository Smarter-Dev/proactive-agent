"""Provider routing for the standalone agent and skim models."""

from __future__ import annotations

import os

from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles.anthropic import AnthropicModelProfile
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

from proactive_agent.credentials import get_credential, require_credential

# Prompt caching on every Claude request: the tool definitions, the system
# prompt and the newest message, three of Anthropic's four breakpoints, all on
# the 1-hour TTL. The guild system prompt and tool set never change and the
# history is append-only, so each wake reads back everything up to its new
# brief. Wakes come a median 15 minutes apart and 62% within an hour, so a
# 5-minute entry on the history would usually be gone by the next wake. One
# TTL also makes every cache write a 1-hour write, which is how smarter-dev's
# llm_pricing prices them.
ANTHROPIC_CACHE_TTL = "1h"
# The same TTL in seconds: idle.py sets the fold's moment from it, so the fold
# and the cache cannot drift apart.
ANTHROPIC_CACHE_TTL_SECONDS = {"5m": 300, "1h": 3600}[ANTHROPIC_CACHE_TTL]
ANTHROPIC_CACHE_SETTINGS = AnthropicModelSettings(
    anthropic_cache_tool_definitions=ANTHROPIC_CACHE_TTL,
    anthropic_cache_instructions=ANTHROPIC_CACHE_TTL,
    anthropic_cache_messages=ANTHROPIC_CACHE_TTL,
)


def anthropic_api_key() -> str:
    """The direct Claude API key (see ``credentials`` for where it is read)."""
    return require_credential("anthropic-api-key")


class SchemaEnforcementFailed(UnexpectedModelBehavior):
    """Retain usage for metering without exposing rejected output to the agent."""

    def __init__(self, usage: RequestUsage):
        super().__init__("Anthropic returned schema_enforcement_failed")
        self.usage = usage


class _ClaudeModel(AnthropicModel):
    # Agent.run uses request() even when the SDK streams internally. Never
    # expose incremental tool calls before the final stop reason arrives.
    request_stream = Model.request_stream

    async def request(self, messages, model_settings, model_request_parameters):
        response = await super().request(
            messages, model_settings, model_request_parameters
        )
        # Pydantic AI keeps unknown stop reasons only in provider_details.
        stop_reason = (response.provider_details or {}).get("finish_reason")
        if stop_reason == "schema_enforcement_failed":
            raise SchemaEnforcementFailed(response.usage)
        return response


class _Opus56Model(_ClaudeModel):
    def prepare_request(self, model_settings, model_request_parameters):
        settings, params = super().prepare_request(
            model_settings, model_request_parameters
        )
        # Provider-specific settings and raw body overrides take precedence
        # over the profile, even when it says thinking is always on.
        settings = dict(settings or {})
        settings["anthropic_thinking"] = {
            **(settings.get("anthropic_thinking") or {}),
            "type": "adaptive",
        }
        settings.pop("anthropic_speed", None)
        # Pydantic AI maps a named thinking level to effort itself.
        effort = settings.get("anthropic_effort")
        if not effort and not isinstance(params.thinking, str):
            settings["anthropic_effort"] = "medium"
        if extra := settings.get("extra_body"):
            settings["extra_body"] = {
                k: v
                for k, v in extra.items()
                if k not in {"thinking", "speed", "tool_choice"}
            }
        return settings, params


def reasoning_settings(
    model: Model, effort: str, *, cache_messages: bool = True
) -> ModelSettings:
    """Reasoning ``effort`` in ``model``'s own dialect.

    A Claude model gets adaptive thinking at that effort, never an OpenAI
    ``openai_reasoning_effort`` it would not read. ``cache_messages=False`` is
    for an agent that answers in one request (a web summary): it drops the
    message cache breakpoint, which would only bill the prompt at the 1-hour
    write rate; the system-prompt breakpoint stays.
    """
    if isinstance(model, AnthropicModel):
        settings = AnthropicModelSettings(
            anthropic_thinking={"type": "adaptive"}, anthropic_effort=effort
        )
        if not cache_messages:
            settings["anthropic_cache_messages"] = False
        return settings
    return OpenAIChatModelSettings(openai_reasoning_effort=effort)


def build_model(model_id: str) -> Model:
    """Build the same provider class used by the integrated proactive bot."""
    # Claude first: Anthropic serves it directly, with the funded key and
    # 1-hour prompt caching, even when a LiteLLM proxy is configured.
    if model_id.startswith("claude-"):
        provider = AnthropicProvider(api_key=anthropic_api_key())
        # Offer structured output tools on auto for every Claude model.
        overrides = AnthropicModelProfile(supports_forced_tool_choice=False)
        model_cls = _ClaudeModel
        if model_id.startswith("claude-opus-5-6"):
            # Pydantic AI 2.57 treats 5.6 as generic Opus 5. It already
            # disallows sampling and budget thinking and supports adaptive.
            overrides.update(
                thinking_always_enabled=True,
                anthropic_binds_thinking_blocks=True,
                anthropic_supports_fast_speed=False,
                anthropic_disallows_top_effort_when_thinking_disabled=False,
            )
            model_cls = _Opus56Model
        return model_cls(
            model_id,
            provider=provider,
            profile=merge_profile(provider.model_profile(model_id), overrides),
            settings=ANTHROPIC_CACHE_SETTINGS,
        )
    if model_id.startswith("anthropic/"):
        # OpenRouter's Claude ids would skip the direct key and its caching,
        # and price as OpenRouter rows. Fail at startup with the fix instead.
        raise ValueError(
            f"{model_id!r}: Claude models are served directly by Anthropic; "
            "use the direct id (e.g. claude-opus-5-6)"
        )
    litellm_endpoint = os.getenv("LITELLM_ENDPOINT", "").rstrip("/")
    litellm_api_key = get_credential("litellm-api-key")
    if litellm_endpoint and litellm_api_key:
        if not litellm_endpoint.endswith("/v1"):
            litellm_endpoint += "/v1"
        return OpenAIChatModel(
            model_id,
            provider=OpenAIProvider(
                base_url=litellm_endpoint,
                api_key=litellm_api_key,
            ),
            profile=OpenAIModelProfile(
                openai_supports_tool_choice_required=False,
                openai_chat_supports_multiple_system_messages=False,
            ),
        )
    if model_id.startswith("gemini-"):
        return GoogleModel(
            model_id,
            provider=GoogleProvider(api_key=require_credential("gemini-api-key")),
        )
    # The bare Kimi id was an OpenCode Zen name; OpenRouter spells it with the
    # author's prefix.
    if model_id == "kimi-k3":
        model_id = "moonshotai/kimi-k3"
    return OpenAIChatModel(
        model_id,
        provider=OpenRouterProvider(api_key=require_credential("openrouter-api-key")),
    )
