"""Claude runs on Anthropic's own API: routing, caching, tool choice, usage,
and thinking blocks that are only replayed where they are still valid.

Every model call here goes to ``claude_fakes.ClaudeServer``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from claude_fakes import (
    ClaudeServer,
    cache_controls,
    text_reply,
    thinking_blocks,
    tool_reply,
)
from jsonschema import Draft202012Validator
from purge_fakes import UserBlockList
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile, merge_profile

from proactive_agent import models
from proactive_agent.agent import (
    KimiAgentRunner,
    WatchDecisions,
    compact_agent_history,
    drop_other_models_claude_thinking,
    self_compaction_summary,
    strip_claude_thinking,
    usage_dict,
)
from proactive_agent.capabilities import (
    HandlerPlan,
    HandlerVerdict,
    ImageVerdict,
    WebSummarizer,
)
from proactive_agent.config import Settings
from proactive_agent.credentials import MissingCredentialError, encode_credential
from proactive_agent.dream import DreamAnswer
from proactive_agent.parity import build_proactive_agent
from proactive_agent.runtime import GuildRuntime
from proactive_agent.usage_meter import UsageMeter

ONE_HOUR = {"type": "ephemeral", "ttl": "1h"}


@pytest.fixture
def no_keys(monkeypatch):
    monkeypatch.delenv("KMSVP8", raising=False)
    monkeypatch.delenv("LITELLM_ENDPOINT", raising=False)
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)


def serve(monkeypatch, *replies) -> ClaudeServer:
    """Route every AnthropicProvider build_model makes to a fake server."""
    server = ClaudeServer(replies)
    keys: list[str] = []

    def provider(*, api_key):
        keys.append(api_key)
        return server.provider(api_key)

    monkeypatch.setattr(models, "AnthropicProvider", provider)
    server.keys = keys
    return server


def thinking(text: str, model: str = "claude-opus-5-6") -> ModelResponse:
    return ModelResponse(
        parts=[
            ThinkingPart(
                content=text, signature=f"sig-{text}", provider_name="anthropic"
            ),
            TextPart(f"answer after {text}"),
        ],
        model_name=model,
        provider_name="anthropic",
    )


def turn(prompt: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(prompt)])


def kinds(message: ModelResponse) -> list[str]:
    return [part.part_kind for part in message.parts]


# --- routing -----------------------------------------------------------------


@pytest.mark.parametrize(
    "model_id", ["claude-opus-5-6", "claude-sonnet-5-5", "claude-haiku-5-5"]
)
def test_claude_ids_go_to_anthropic_on_the_claude_key(
    monkeypatch, no_keys, model_id
) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("from-claude-name"))
    server = serve(monkeypatch)

    model = models.build_model(model_id)

    assert isinstance(model, AnthropicModel)
    assert model.model_name == model_id
    assert server.keys == ["from-claude-name"]
    assert model.profile["supports_forced_tool_choice"] is False
    assert model.settings == {
        "anthropic_cache_tool_definitions": "1h",
        "anthropic_cache_instructions": "1h",
        "anthropic_cache_messages": "1h",
    }


def test_legacy_anthropic_names_are_ignored(monkeypatch, no_keys) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "legacy")
    monkeypatch.setenv("CLAUDE_API_KEY", "legacy")
    with pytest.raises(MissingCredentialError):
        models.anthropic_api_key()
    with pytest.raises(MissingCredentialError):
        models.build_model("claude-opus-5-6")


def test_openrouter_claude_ids_are_refused(no_keys) -> None:
    with pytest.raises(ValueError, match="claude-opus-5-6"):
        models.build_model("anthropic/claude-sonnet-5.5")


def test_claude_skips_the_litellm_proxy(monkeypatch, no_keys) -> None:
    from pydantic_ai.models.openai import OpenAIChatModel

    monkeypatch.setenv("KMSVP8", encode_credential("claude"))
    monkeypatch.setenv("LITELLM_ENDPOINT", "http://litellm.test")
    monkeypatch.setenv("LITELLM_API_KEY", "litellm")
    server = serve(monkeypatch)

    assert isinstance(models.build_model("claude-opus-5-6"), AnthropicModel)
    assert server.keys == ["claude"]
    with pytest.raises(ValueError, match="claude-opus-5-6"):
        models.build_model("anthropic/claude-sonnet-5.5")
    # Everything else still goes through the proxy when it is configured.
    assert isinstance(models.build_model("z-ai/glm-5.3-flash"), OpenAIChatModel)


def test_bare_kimi_id_goes_to_openrouter(monkeypatch, no_keys) -> None:
    monkeypatch.setenv("RCGW3A", encode_credential("or"))

    model = models.build_model("kimi-k3")

    assert not isinstance(model, AnthropicModel)
    assert model.model_name == "moonshotai/kimi-k3"


# --- the request Opus 5.6 receives ------------------------------------------


class Decisions(BaseModel):
    keep: list[str]


async def test_structured_output_is_cached_and_never_forces_a_tool(
    monkeypatch, no_keys
) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    server = serve(
        monkeypatch,
        tool_reply(
            "final_result",
            {"keep": ["w1"]},
            input_tokens=12,
            cache_read=2_000,
            cache_write_1h=3_000,
        ),
    )
    agent = Agent(
        models.build_model("claude-opus-5-6"),
        output_type=Decisions,
        system_prompt="You decide which watch instructions to keep.",
    )

    @agent.tool_plain
    def list_channels() -> str:
        """List the enabled channels."""
        return "#general"

    result = await agent.run("w1: watch for release questions")

    assert result.output == Decisions(keep=["w1"])
    (body,) = server.requests
    # Claude must choose tools automatically, even for structured output.
    assert body.get("tool_choice", {"type": "auto"})["type"] == "auto"
    # One 1-hour breakpoint each on the tools, the system prompt and the
    # newest message, inside Anthropic's limit of four.
    assert body["tools"][-1]["cache_control"] == ONE_HOUR
    assert body["system"][-1]["cache_control"] == ONE_HOUR
    assert body["messages"][-1]["content"][-1]["cache_control"] == ONE_HOUR
    assert cache_controls(body) == [ONE_HOUR] * 3
    # Opus 5.6 rejects sampling parameters and disabled thinking.
    assert not {"temperature", "top_p", "top_k"} & body.keys()
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "medium"
    assert "speed" not in body
    # Cache reads and writes are both inside input_tokens.
    assert usage_dict(result.usage) == {
        "input_tokens": 5_012,
        "output_tokens": 5,
        "cache_read_tokens": 2_000,
        "cache_write_tokens": 3_000,
    }


@pytest.mark.parametrize("structured", [False, True])
async def test_opus_55_keeps_its_original_profile_and_request(
    monkeypatch, no_keys, structured
) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    model_id = "claude-opus-5-5"
    reply = text_reply('{"keep":[]}' if structured else "ok")
    server = serve(monkeypatch, reply, reply)
    # Reproduce the pre-migration builder independently of the 5.6 override.
    provider = server.provider()
    original = AnthropicModel(
        model_id,
        provider=provider,
        profile=merge_profile(
            provider.model_profile(model_id),
            ModelProfile(supports_forced_tool_choice=False),
        ),
        settings=models.ANTHROPIC_CACHE_SETTINGS,
    )
    current = models.build_model(model_id)
    assert current.profile == original.profile
    for model in (original, current):
        await Agent(model, output_type=Decisions if structured else str).run("brief")

    before, after = server.requests
    assert after == before
    assert "thinking" not in after
    assert "effort" not in after.get("output_config", {})


async def test_opus_56_snapshot_keeps_thinking_options(monkeypatch, no_keys) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    server = serve(monkeypatch, text_reply("ok"))
    model = models.build_model("claude-opus-5-6-20261221")
    await Agent(model).run(
        "brief",
        model_settings={
            "anthropic_thinking": {"type": "adaptive", "display": "omitted"}
        },
    )

    (body,) = server.requests
    assert body["model"] == "claude-opus-5-6-20261221"
    assert body["thinking"] == {"type": "adaptive", "display": "omitted"}
    assert body["output_config"]["effort"] == "medium"


async def test_opus_56_profile_and_request_overrides(monkeypatch, no_keys) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    server = serve(monkeypatch, text_reply("ok"))
    model = models.build_model("claude-opus-5-6")
    assert model.profile["thinking_always_enabled"]
    assert model.profile["anthropic_supports_adaptive_thinking"]
    assert model.profile["anthropic_disallows_budget_thinking"]
    assert model.profile["anthropic_disallows_sampling_settings"]
    assert model.profile["anthropic_binds_thinking_blocks"]
    assert not model.profile["anthropic_supports_fast_speed"]

    with pytest.warns(UserWarning, match="Sampling parameters"):
        await Agent(model).run(
            "brief",
            model_settings={
                "temperature": 0.1,
                "top_p": 0.5,
                "top_k": 1,
                "thinking": False,
                "anthropic_thinking": {"type": "disabled"},
                "anthropic_speed": "fast",
                "anthropic_effort": "high",
                "extra_body": {"thinking": {"type": "disabled"}, "speed": "fast"},
            },
        )
    (body,) = server.requests
    assert not {"temperature", "top_p", "top_k", "speed"} & body.keys()
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "high"


@pytest.mark.parametrize("streamed", [False, True])
async def test_failed_schema_discards_every_tool_call_but_keeps_usage(
    monkeypatch, no_keys, streamed
) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    reply = tool_reply("send", {"text": "one"}, cache_read=20, cache_write_1h=30)
    reply["content"].append(
        {**reply["content"][0], "id": "toolu_2", "input": {"text": "two"}}
    )
    reply["stop_reason"] = "schema_enforcement_failed"
    server = serve(monkeypatch, reply)
    meter = UsageMeter()
    model = models.build_model("claude-opus-5-6")
    agent = Agent(meter.wrap(model))
    sent = []

    @agent.tool_plain(strict=True)
    def send(text: str) -> str:
        sent.append(text)
        return "ok"

    with pytest.raises(models.SchemaEnforcementFailed):
        await agent.run("brief", model_settings={} if streamed else {"max_tokens": 256})

    assert sent == []
    (body,) = server.requests
    assert body["stream"] is streamed
    assert body["tools"][0]["strict"]
    assert meter.requests[model.model_name] == [
        {
            "input_tokens": 60,
            "output_tokens": 5,
            "cache_read_tokens": 20,
            "cache_write_tokens": 30,
        }
    ]


# The standard meta-schema permits extension keywords. Close it recursively
# so that e.g. "nullable" fails even inside a nested tool parameter.
STRICT_SCHEMA = Draft202012Validator(
    {
        "$id": "urn:proactive-agent:strict-schema",
        "$dynamicAnchor": "meta",
        "$ref": Draft202012Validator.META_SCHEMA["$id"],
        "unevaluatedProperties": False,
    }
)


@pytest.mark.parametrize(
    "output",
    [str, WatchDecisions, HandlerPlan, HandlerVerdict, ImageVerdict, DreamAnswer],
)
async def test_opus_56_wire_schemas_and_discarded_output(
    monkeypatch, no_keys, output
) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    reply = text_reply('{"decisions":[]}')
    reply["stop_reason"] = "schema_enforcement_failed"
    server = serve(monkeypatch, reply)
    model = models.build_model("claude-opus-5-6")
    agent = (
        build_proactive_agent(model, system_prompt="guild")
        if output is str
        else Agent(model, output_type=output)
    )
    with pytest.raises(models.SchemaEnforcementFailed):
        await agent.run("brief")
    (body,) = server.requests
    schemas = (
        [tool["input_schema"] for tool in body["tools"]]
        if output is str
        else [body["output_config"]["format"]["schema"]]
    )
    assert schemas
    for schema in schemas:
        STRICT_SCHEMA.validate(schema)


async def test_a_wake_reports_its_cache_writes(monkeypatch, no_keys) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    serve(monkeypatch, text_reply("nothing to do", cache_write_1h=4_096))
    runner = KimiAgentRunner(
        agent=Agent(models.build_model("claude-opus-5-6"), system_prompt="guild"),
        summarize=AsyncMock(),
    )

    _, usage = await runner.wake("brief", deps=None)

    assert usage["cache_write_tokens"] == 4_096


# --- thinking blocks ---------------------------------------------------------


def test_strip_keeps_text_tool_calls_and_other_providers_thinking() -> None:
    gemini = ModelResponse(
        parts=[
            ThinkingPart(content="g", provider_name="google-gla"),
            ToolCallPart("lookup", {"id": "1"}),
        ]
    )
    history = [turn("a"), thinking("one"), turn("b"), gemini]

    stripped = strip_claude_thinking(history)

    assert kinds(stripped[1]) == ["text"]
    assert stripped[3] is gemini
    assert kinds(history[1]) == ["thinking", "text"]  # input untouched


def test_strip_returns_the_same_list_when_nothing_changes() -> None:
    history = [turn("a"), ModelResponse(parts=[TextPart("x")])]

    assert strip_claude_thinking(history) is history


def test_strip_from_an_index_leaves_earlier_blocks() -> None:
    history = [turn("a"), thinking("one"), turn("b"), thinking("two")]

    stripped = strip_claude_thinking(history, start=2)

    assert kinds(stripped[1]) == ["thinking", "text"]
    assert kinds(stripped[3]) == ["text"]


async def test_compaction_strips_thinking_from_the_kept_tail() -> None:
    history = [turn("a"), thinking("one"), turn("b" * 4000), thinking("two")]

    compacted = await compact_agent_history(
        history,
        token_limit=10,
        summarize=AsyncMock(return_value="note"),
        keep_messages=2,
    )

    assert "COMPACTION MEMORY NOTE" in compacted[0].parts[0].content
    assert compacted[-1].parts == [TextPart("answer after two")]


async def test_the_summarizer_never_receives_claude_thinking(
    monkeypatch, no_keys
) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    server = serve(monkeypatch, text_reply("memory note"))
    history = [
        turn("a"),
        ModelResponse(
            parts=[
                ThinkingPart(content="t", signature="sig", provider_name="anthropic"),
                ToolCallPart("lookup", {"id": "1"}, tool_call_id="c1"),
            ],
            model_name="claude-opus-5-6",
            provider_name="anthropic",
        ),
        ModelRequest(parts=[ToolReturnPart("lookup", "found", tool_call_id="c1")]),
        thinking("two"),
        turn("c"),
        # A reply of nothing but thinking: it goes whole, never sent empty.
        ModelResponse(
            parts=[ThinkingPart(content="o", signature="s", provider_name="anthropic")],
            model_name="claude-opus-5-6",
            provider_name="anthropic",
        ),
        turn("d"),
    ]

    note, _ = await self_compaction_summary(
        models.build_model("claude-opus-5-6"), history
    )

    assert note == "memory note"
    assert thinking_blocks(server.requests[0]) == []
    assert all(message["content"] for message in server.requests[0]["messages"])
    assert kinds(history[1]) == ["thinking", "tool-call"]  # stored copy intact
    # One request whose prefix nothing reuses: no 1-hour write of the history.
    assert cache_controls(server.requests[0]) == []


# --- the models this worker runs (#199) -----------------------------------------


def test_the_defaults_are_opus_and_haiku_on_the_direct_key(monkeypatch) -> None:
    for name in ("PROACTIVE_AGENT_MODEL", "PROACTIVE_WEB_SUMMARIZER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)

    assert settings.proactive_agent_model == "claude-opus-5-6"
    # Was OpenRouter's retired openai/gpt-5.6-luna, which nothing overrode.
    assert settings.proactive_web_summarizer_model == "claude-haiku-5-5"


async def test_the_web_summarizer_speaks_claude_and_caches_only_its_prompt(
    monkeypatch, no_keys
) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    server = serve(monkeypatch, text_reply("the page says hi", cache_write_1h=600))
    summarize = WebSummarizer(models.build_model("claude-haiku-5-5"))

    summary = await summarize(
        instruction="what does it say", content="hi", title="t", url="https://x.test"
    )

    assert summary == "the page says hi"
    (body,) = server.requests
    assert body["model"] == "claude-haiku-5-5"
    # Luna's openai_reasoning_effort became Claude's own effort knob.
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "medium"
    assert "reasoning_effort" not in json.dumps(body)
    # The page is read once: only the system prompt carries a breakpoint.
    assert body["system"][-1]["cache_control"] == ONE_HOUR
    assert cache_controls(body) == [ONE_HOUR]


def test_reasoning_settings_keep_openai_effort_for_other_models() -> None:
    assert models.reasoning_settings(TestModel(), "low") == {
        "openai_reasoning_effort": "low"
    }


def test_a_model_switch_drops_the_earlier_models_leading_blocks() -> None:
    history = [
        turn("a"),
        thinking("old", model="claude-sonnet-5-5"),
        turn("b"),
        thinking("new", model="claude-opus-5-6"),
    ]

    kept = drop_other_models_claude_thinking(history, "claude-opus-5-6")

    assert kinds(kept[1]) == ["text"]
    assert kept[3] is history[3]


def test_same_model_history_is_left_alone() -> None:
    history = [turn("a"), thinking("one"), turn("b"), thinking("two")]

    assert drop_other_models_claude_thinking(history, "claude-opus-5-6") is history


async def test_opus_56_wake_keeps_only_its_own_signed_thinking(
    monkeypatch, no_keys
) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    server = serve(monkeypatch, text_reply("ok"))
    fixture = Path(__file__).parent / "fixtures" / "worker_history_v1.json"
    history = ModelMessagesTypeAdapter.validate_json(fixture.read_bytes())
    history.extend([turn("new wake"), thinking("current")])
    stored = ModelMessagesTypeAdapter.dump_json(history)
    runner = KimiAgentRunner(
        agent=Agent(models.build_model("claude-opus-5-6"), system_prompt="guild"),
        summarize=AsyncMock(),
        history=list(history),
    )

    await runner.wake("brief", deps=None)

    (body,) = server.requests
    assert thinking_blocks(body) == [
        {"type": "thinking", "thinking": "current", "signature": "sig-current"}
    ]
    blocks = [block for message in body["messages"] for block in message["content"]]
    (call,) = [b for b in blocks if b["type"] == "tool_use"]
    assert call["name"] == "read_channel"
    assert any(b.get("tool_use_id") == call["id"] for b in blocks)
    assert ModelMessagesTypeAdapter.dump_json(runner.history[: len(history)]) == stored


async def test_a_wake_on_a_new_claude_model_sends_no_foreign_thinking(
    monkeypatch, no_keys
) -> None:
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    server = serve(monkeypatch, text_reply("ok"))
    # Opus, then Sonnet, then back to Opus: Sonnet's block sits in the middle.
    history = [
        turn("a"),
        thinking("opus-1"),
        turn("b"),
        thinking("sonnet", model="claude-sonnet-5-5"),
        turn("c"),
        thinking("opus-2"),
    ]
    runner = KimiAgentRunner(
        agent=Agent(models.build_model("claude-opus-5-6"), system_prompt="guild"),
        summarize=AsyncMock(),
        history=list(history),
    )

    await runner.wake("brief", deps=None)

    assert [block["thinking"] for block in thinking_blocks(server.requests[0])] == [
        "opus-1",
        "opus-2",
    ]
    # The stored history keeps Sonnet's block for a move back to Sonnet.
    assert runner.history[: len(history)] == history


def test_a_thinking_only_response_goes_and_its_neighbours_merge() -> None:
    from pydantic_ai.messages import RetryPromptPart

    only = ModelResponse(
        parts=[ThinkingPart(content="t", signature="s", provider_name="anthropic")],
        model_name="claude-sonnet-5-5",
        provider_name="anthropic",
    )
    retry = ModelRequest(parts=[RetryPromptPart("Please answer.")])
    history = [turn("a"), only, retry, ModelResponse(parts=[TextPart("x")]), turn("b")]

    sent = drop_other_models_claude_thinking(history, "claude-opus-5-6")

    assert len(sent) == 3
    assert [part.part_kind for part in sent[0].parts] == ["user-prompt", "retry-prompt"]
    # The same holds for an edit: everything after it goes, none before.
    assert strip_claude_thinking(history, start=1) == sent


def test_blanking_an_opted_out_member_drops_thinking_after_the_edit() -> None:
    before = thinking("before")
    history = [
        turn("first wake"),
        before,
        turn("[id=1] <@999123456789012345> hello"),
        thinking("after"),
    ]
    runner = SimpleNamespace(history=history)
    guild = GuildRuntime(
        guild_id="111",
        engine=SimpleNamespace(agent_runner=runner),
        history_repository=None,
        history_writer=None,
        api=None,
        discord=None,
        redis=None,
        queue=None,
        journal=None,
        bot_user_id="bot",
        guild_name="guild",
        summarize_web=None,
        image_capabilities=None,
        media_reader=None,
        author_handler=None,
        blocked_users=UserBlockList("999123456789012345"),
    )

    guild._scrub_runner_history()

    scrubbed = runner.history
    assert "999123456789012345" not in scrubbed[2].parts[0].content
    assert kinds(scrubbed[1]) == ["thinking", "text"]
    assert kinds(scrubbed[3]) == ["text"]
    # Round-trips like any stored history.
    ModelMessagesTypeAdapter.validate_python(
        ModelMessagesTypeAdapter.dump_python(scrubbed)
    )
