"""A wake's usage report carries each provider request, its capabilities'
spend, and what a failed wake was billed for (#211).

The wake runs through the real GuildRuntime, AgentEngine and KimiAgentRunner;
only the models are FunctionModels answering with known per-request usage, and
the bot API is the in-memory FakeAPI that keeps every usage report.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import fakeredis.aioredis
import jsonschema
import pytest
from purge_fakes import (
    CHANNEL,
    GUILD,
    FakeAPI,
    batch,
    make_runtime,
    raw_history_with_target,
)
from pydantic_ai import Agent, RunContext
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from proactive_agent.agent import KimiAgentRunner, self_compaction_summary
from proactive_agent.capabilities import WebSummarizer
from proactive_agent.contracts import NotificationEnvelope, TokenUsage
from proactive_agent.engine import AgentEngine, SkimRunner
from proactive_agent.history import DebouncedHistoryWriter, GuildHistoryRepository
from proactive_agent.idle import IdleHistoryCompactor
from proactive_agent.parity import ProactiveDeps
from proactive_agent.queue import RedisWakeQueue, StreamNotification, WakeBatch

AGENT = "claude-opus-5-6"
SUMMARIZER = "claude-haiku-5-5"
FIRST = RequestUsage(input_tokens=120_000, output_tokens=40, cache_read_tokens=100_000)
SECOND = RequestUsage(input_tokens=121_000, output_tokens=60, cache_write_tokens=900)
SUMMARY = RequestUsage(input_tokens=150_000, output_tokens=300)


def request(usage: RequestUsage) -> dict:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
    }


def agent_model(*, fail_second: bool = False) -> FunctionModel:
    def respond(messages, info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart("read_page", {"url": "https://example.test"})],
                usage=FIRST,
            )
        if fail_second:
            raise ModelHTTPError(500, AGENT)
        return ModelResponse(parts=[TextPart("done")], usage=SECOND)

    return FunctionModel(respond, model_name=AGENT)


def summarizer_model() -> FunctionModel:
    return FunctionModel(
        lambda messages, info: ModelResponse(
            parts=[TextPart("a summary")], usage=SUMMARY
        ),
        model_name=SUMMARIZER,
    )


def build_agent(model: FunctionModel) -> Agent:
    agent = Agent(model, deps_type=ProactiveDeps)

    @agent.tool
    async def read_page(ctx: RunContext[ProactiveDeps], url: str) -> str:
        return await ctx.deps.summarize_web(
            instruction="summarize", content="page text", title="t", url=url
        )

    return agent


@pytest.fixture
def runtime_and_api():
    redis_client = fakeredis.aioredis.FakeRedis(decode_responses=False)
    api = FakeAPI()
    api.addenda[GUILD] = {CHANNEL: ""}
    repository = GuildHistoryRepository(redis_client, api)
    writer = DebouncedHistoryWriter(repository, api, debounce_seconds=0)
    runtime = make_runtime(redis_client, api, repository, writer)
    runtime.summarize_web = WebSummarizer(summarizer_model())
    runtime.image_capabilities = SimpleNamespace(review=None, generate=None)

    def use(model: FunctionModel):
        runtime.engine = AgentEngine(
            agent_runner=KimiAgentRunner(
                agent=build_agent(model), summarize=None, model_id=AGENT
            ),
            skim=SkimRunner(summarizer_model()),
            agent_model_id=AGENT,
            skim_model_id=SUMMARIZER,
            deps_factory=None,
        )
        return runtime

    yield use, api, writer


async def test_a_wake_reports_each_request_and_its_capabilities(runtime_and_api):
    use, api, writer = runtime_and_api
    wake = batch()

    await use(agent_model()).process(wake)
    await writer.close(timeout=1)

    [report] = api.usage_reports
    entries = {entry["model_id"]: entry for entry in report["entries"]}
    assert entries[AGENT]["requests"] == [request(FIRST), request(SECOND)]
    assert entries[AGENT]["input_tokens"] == FIRST.input_tokens + SECOND.input_tokens
    assert entries[AGENT]["cache_write_tokens"] == SECOND.cache_write_tokens
    # The web summarizer a tool called is billed with the wake.
    assert entries[SUMMARIZER]["requests"] == [request(SUMMARY)]
    assert entries[SUMMARIZER]["input_tokens"] == SUMMARY.input_tokens
    assert {entry["operation"] for entry in report["entries"]} == {"agent"}
    # One attempt's own id, under the wake's.
    assert report["wake_id"].startswith(f"{wake.wake_id}:")
    assert len(report["wake_id"]) <= 64


async def test_a_wake_that_fails_reports_what_the_provider_billed(runtime_and_api):
    use, api, writer = runtime_and_api
    runtime = use(agent_model(fail_second=True))

    with pytest.raises(ModelHTTPError):
        await runtime.process(batch())
    with pytest.raises(ModelHTTPError):
        await runtime.process(batch())
    await writer.close(timeout=1)

    first, retry = api.usage_reports
    for report in (first, retry):
        entries = {entry["model_id"]: entry for entry in report["entries"]}
        assert entries[AGENT]["requests"] == [request(FIRST)]
        assert entries[SUMMARIZER]["requests"] == [request(SUMMARY)]
        assert report["responses"] == 0
    # The retry ran the model again: its report must not replay the first's.
    assert first["wake_id"] != retry["wake_id"]
    assert runtime.engine.agent_runner.unreported_usage == {}


def _several_notifications_batch() -> WakeBatch:
    """A wake batch of a mention, a reply and a watcher summary, in two
    channels, with a non-waking notification pending."""
    from datetime import UTC, datetime
    from uuid import uuid4

    def envelope(kind, channel_id, *, wakes=True):
        return NotificationEnvelope(
            schema_version=1,
            notification_id=uuid4(),
            guild_id=GUILD,
            channel_id=channel_id,
            channel_name="general",
            kind=kind,
            created_at=datetime.now(UTC),
            body="PRIVATE message text from somebody",
            message_ids=("1",),
            wakes=wakes,
            passive=False,
            watcher_usage={},
            trace_id=uuid4(),
        )

    waking = [
        StreamNotification(stream_id=f"{i}-0", envelope=e)
        for i, e in enumerate(
            [
                envelope("mention", CHANNEL),
                envelope("reply_to_bot", CHANNEL),
                envelope("watcher_summary", "777"),
            ]
        )
    ]
    return WakeBatch(
        guild_id=GUILD,
        wake_id=str(waking[0].envelope.notification_id),
        ready_ids=[],
        waking=waking,
        pending=[envelope("mode_change", "888", wakes=False)],
        dropped=0,
    )


async def test_a_wake_reports_what_woke_it_and_what_it_did(runtime_and_api):
    use, api, writer = runtime_and_api
    wake = batch()

    await use(agent_model()).process(wake)
    await writer.close(timeout=1)

    [report] = api.usage_reports
    assert report["wake"] == {
        "wake_id": wake.wake_id,
        "outcome": "completed",
        "triggers": ["mention"],
        "channel_ids": [CHANNEL],
        "notification_ids": [wake.wake_id],
        "tool_calls": {"read_page": 1},
        "reactions": 0,
        "memory_edits": 0,
    }
    # The attempt's row id is the wake id and an attempt suffix, so the
    # wake id in the report is the join key to the bot's watcher row.
    assert report["wake_id"].startswith(f"{report['wake']['wake_id']}:")


async def test_every_trigger_and_channel_of_a_batch_is_reported(runtime_and_api):
    use, api, writer = runtime_and_api
    wake = _several_notifications_batch()

    await use(agent_model()).process(wake)
    await writer.close(timeout=1)

    [report] = api.usage_reports
    sent = report["wake"]
    assert sent["triggers"] == ["mention", "reply", "watcher"]
    assert sent["channel_ids"] == sorted([CHANNEL, "777"])
    assert sent["notification_ids"] == [
        str(item.envelope.notification_id) for item in wake.waking
    ]
    # Only what woke the agent: the pending mode change is context.
    assert "888" not in sent["channel_ids"]
    # Ids, kinds and counts only: nothing a member wrote.
    assert "PRIVATE" not in json.dumps(sent)


async def test_a_failed_wake_reports_its_trigger_without_inventing_activity(
    runtime_and_api,
):
    use, api, writer = runtime_and_api
    runtime = use(agent_model(fail_second=True))
    wake = batch()

    with pytest.raises(ModelHTTPError):
        await runtime.process(wake)
    await writer.close(timeout=1)

    [report] = api.usage_reports
    assert report["wake"] == {
        "wake_id": wake.wake_id,
        "outcome": "failed",
        "triggers": ["mention"],
        "channel_ids": [CHANNEL],
        "notification_ids": [wake.wake_id],
    }


def invented_tools_model(*names: str) -> FunctionModel:
    """A model that calls a real tool, then tools the agent does not have."""

    def respond(messages, info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart("read_page", {"url": "https://example.test"}),
                    *(ToolCallPart(name, {}) for name in names),
                ],
                usage=FIRST,
            )
        return ModelResponse(parts=[TextPart("done")], usage=SECOND)

    return FunctionModel(respond, model_name=AGENT)


@pytest.mark.parametrize(
    "invented",
    ["mcp:server_tool", "a tool with spaces", "x" * 65, "naïve_tool"],
)
async def test_a_tool_the_agent_does_not_have_is_counted_as_unknown_tool(
    runtime_and_api, invented
):
    use, api, writer = runtime_and_api
    wake = batch()

    await use(invented_tools_model(invented)).process(wake)
    await writer.close(timeout=1)

    [report] = api.usage_reports
    # The wake object is still there, and the invented name is not.
    assert report["wake"]["tool_calls"] == {"read_page": 1, "unknown_tool": 1}
    assert invented not in json.dumps(report["wake"])


async def test_unknown_tool_names_are_pooled_into_one_count(runtime_and_api):
    use, api, writer = runtime_and_api

    await use(invented_tools_model("mcp:a", "mcp:b", "mcp:a")).process(batch())
    await writer.close(timeout=1)

    [report] = api.usage_reports
    assert report["wake"]["tool_calls"] == {"read_page": 1, "unknown_tool": 3}


def test_a_well_formed_name_the_agent_has_no_tool_for_is_unknown_too():
    from proactive_agent.agent import tool_call_counts

    messages = [
        ModelResponse(
            parts=[ToolCallPart("read_page", {}), ToolCallPart("well_formed", {})]
        )
    ]

    assert tool_call_counts(messages, frozenset({"read_page"})) == {
        "read_page": 1,
        "unknown_tool": 1,
    }
    # Without a tool list only the ledger's own name rule applies.
    assert tool_call_counts(messages) == {"read_page": 1, "well_formed": 1}


def test_a_long_wake_keeps_its_wake_id_and_stays_within_the_web_limits():
    from proactive_agent.runtime import _wake_report

    wake = _several_notifications_batch()
    template = wake.waking[0]
    many = [
        StreamNotification(
            stream_id=f"{i}-0",
            envelope=template.envelope.model_copy(
                update={
                    "notification_id": uuid4(),
                    "channel_id": str(1000 + i),
                }
            ),
        )
        for i in range(150)
    ]
    long_wake = WakeBatch(
        guild_id=GUILD,
        wake_id=str(many[0].envelope.notification_id),
        ready_ids=[],
        waking=many,
        pending=[],
        dropped=0,
    )

    report = _wake_report(long_wake, None, "completed")

    assert len(report["notification_ids"]) == 100
    assert len(report["channel_ids"]) == 100
    # The wake id is the first notification, so the cut never loses it.
    assert report["notification_ids"][0] == report["wake_id"]


def test_reactions_and_memory_edits_are_counted():
    from proactive_agent.runtime import _wake_report
    from proactive_agent.types import ActivationResult, ProposedReaction

    result = ActivationResult(
        responses=[],
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=0,
        model_id=AGENT,
        reactions=(
            ProposedReaction(channel_id=CHANNEL, message_id="1", emoji="x"),
            ProposedReaction(channel_id=CHANNEL, message_id="2", emoji="y"),
        ),
        details={
            "agent": {"tool_calls": 3, "tool_calls_by_name": {"react_to_message": 2}},
            "watch_instruction_updates": 1,
        },
    )

    report = _wake_report(batch(), result, "completed")

    assert report["tool_calls"] == {"react_to_message": 2}
    assert report["reactions"] == 2
    assert report["memory_edits"] == 1


async def test_watcher_usage_with_requests_crosses_the_contract():
    schema = json.loads(
        (
            Path(__file__).parents[1]
            / "contracts/proactive/v1/notification.schema.json"
        ).read_text()
    )
    # A Claude watcher's: the totals hold the cache write its request did.
    usage = {
        "input_tokens": 3,
        "output_tokens": 1,
        "cache_read_tokens": 0,
        "cache_write_tokens": 2,
        "requests": [
            request(RequestUsage(input_tokens=3, output_tokens=1, cache_write_tokens=2))
        ],
    }
    envelope = NotificationEnvelope(
        schema_version=1,
        notification_id="00000000-0000-4000-8000-000000000001",
        guild_id=GUILD,
        channel_id=CHANNEL,
        channel_name="general",
        kind="mention",
        created_at="2026-10-18T12:00:00Z",
        body="hi",
        message_ids=(),
        wakes=True,
        passive=False,
        watcher_usage={"typesafe:jev-1.13.0": usage},
        trace_id="00000000-0000-4000-8000-000000000002",
    )
    jsonschema.validate(envelope.model_dump(mode="json"), schema)
    assert envelope.watcher_usage["typesafe:jev-1.13.0"].cache_write_tokens == 2
    # An old bot's usage, without requests, still validates.
    assert TokenUsage(input_tokens=1).requests is None
    with pytest.raises(ValueError):
        TokenUsage(input_tokens=1, unknown=2)


async def test_a_wake_that_fails_after_the_model_ran_still_reports(runtime_and_api):
    # The model finished and was billed; the history write then failed (a
    # purge or another replica wrote first), and the retry runs it again.
    use, api, writer = runtime_and_api
    runtime = use(agent_model())

    async def history_lost(serialized):
        raise RuntimeError("history write lost")

    runtime._save_history = history_lost
    with pytest.raises(RuntimeError, match="history write lost"):
        await runtime.process(batch())
    await writer.close(timeout=1)

    [report] = api.usage_reports
    entries = {entry["model_id"]: entry for entry in report["entries"]}
    assert entries[AGENT]["requests"] == [request(FIRST), request(SECOND)]
    assert report["responses"] == 0


# A compaction whose summary fails: a thinking-only answer cut off at its
# output limit, billed all the same (Astra's #211 reproduction).
CUT_OFF = RequestUsage(input_tokens=90_000, output_tokens=4_096)


def cut_off_compaction_model() -> FunctionModel:
    def respond(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ThinkingPart("still thinking")],
            usage=CUT_OFF,
            finish_reason="length",
        )

    return FunctionModel(respond, model_name=AGENT)


async def test_a_wake_whose_compaction_fails_reports_its_billed_summary(
    runtime_and_api,
):
    use, api, writer = runtime_and_api
    runtime = use(agent_model())
    runner = runtime.engine.agent_runner
    compaction_model = cut_off_compaction_model()

    async def summarize(messages):
        return await self_compaction_summary(compaction_model, messages)

    runner.summarize = summarize
    runner.token_limit = 1

    async def long_history():
        # Three earlier wakes: past the limit, with turns to fold.
        runner.history = [
            message for _ in range(3) for message in raw_history_with_target()
        ]

    runtime._load_history = long_history

    with pytest.raises(UnexpectedModelBehavior):
        await runtime.process(batch())
    await writer.close(timeout=1)

    [report] = api.usage_reports
    entries = {entry["model_id"]: entry for entry in report["entries"]}
    assert entries[AGENT]["requests"] == [request(CUT_OFF)]
    assert entries[AGENT]["output_tokens"] == CUT_OFF.output_tokens
    assert runner.unreported_usage == {}


async def test_an_idle_fold_whose_summary_fails_reports_its_billed_summary():
    redis_client = fakeredis.aioredis.FakeRedis(decode_responses=False)
    api = FakeAPI()
    repository = GuildHistoryRepository(redis_client, api)
    writer = DebouncedHistoryWriter(repository, api, debounce_seconds=0)
    compaction_model = cut_off_compaction_model()

    async def summarize(_guild_id, messages, _warm):
        return await self_compaction_summary(compaction_model, messages)

    compactor = IdleHistoryCompactor(
        redis_client,
        RedisWakeQueue(redis_client, consumer_name="test"),
        repository,
        writer,
        summarize=summarize,
        api=api,
        model_id=AGENT,
        discord=None,
    )

    folded, usage = await compactor._fold("1", raw_history_with_target(), warm=True)
    await writer.close(timeout=1)

    # The fold still degrades to its note; the summary it paid for is kept.
    assert folded
    assert usage["requests"] == [request(CUT_OFF)]
    assert usage["input_tokens"] == CUT_OFF.input_tokens
