"""One wake's tool limit (#592): 100 calls for every wake, then a reserve of 3
that only posting, file writes and schedule_wake can spend, and nothing else
that ends a wake that long early."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from test_queue import envelope, publish_wake
from test_scheduled import reminder, route
from worker_harness import CHANNEL, GUILD, Guild

from proactive_agent.agent import (
    BUDGET_EXHAUSTED,
    HISTORY_TOKEN_LIMIT,
    MEMORY_NOTE_PREFIX,
    RESERVED_TOOLS,
    KimiAgentRunner,
    ToolBudget,
    WakeActions,
    estimated_history_tokens,
)
from proactive_agent.environment import ChannelEnvironment, InstructionStore
from proactive_agent.keys import READY_STREAM_KEY, ownership_key, wake_stream_key
from proactive_agent.parity import ProactiveDeps, build_proactive_agent
from proactive_agent.queue import RedisWakeQueue
from proactive_agent.worker import ProactiveWorker


class FileAPI:
    def __init__(self):
        self.operations: list[str] = []
        self.scheduled = 0

    async def file_operation(self, guild_id, operation, payload):
        self.operations.append(operation)
        return {"ok": True}

    async def schedule_wake(self, guild_id, payload):
        self.scheduled += 1
        return SimpleNamespace(
            id=uuid4(), due_at=reminder().due_at, run_id=None, note=payload["note"]
        )


async def no_skim(_transcript: str) -> str:
    return ""


def deps_for(api) -> ProactiveDeps:
    return ProactiveDeps(
        guild_id=GUILD,
        discord=None,
        api=api,
        channel_id=CHANNEL,
        enabled_channels={CHANNEL: "general"},
        channel_envs={CHANNEL: ChannelEnvironment(visible=[], bot_user_id="1")},
        instruction_stores={CHANNEL: InstructionStore(seed="")},
        actions=WakeActions(),
        skim_transcript=no_skim,
        budget=ToolBudget(),
    )


def runner_calling(calls: list[tuple[str, dict]], **kwargs) -> KimiAgentRunner:
    """A real agent whose model makes ``calls`` one per request, in a wake
    that starts at each new prompt."""

    def respond(messages, _info) -> ModelResponse:
        done = 0
        for message in reversed(messages):
            if any(isinstance(part, UserPromptPart) for part in message.parts):
                break
            done += isinstance(message, ModelResponse)
        if done < len(calls):
            name, args = calls[done]
            return ModelResponse(parts=[ToolCallPart(name, args, uuid4().hex)])
        return ModelResponse(parts=[TextPart("done")])

    return KimiAgentRunner(
        agent=build_proactive_agent(FunctionModel(respond), system_prompt="s"),
        summarize=kwargs.pop("summarize", None),
        **kwargs,
    )


def results(runner: KimiAgentRunner) -> list[tuple[str, str]]:
    return [
        (part.tool_name, str(part.content))
        for message in runner.history
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


LOOK = ("lookup_message", {"channel_id": CHANNEL, "message_id": "404"})
SEND = ("send_channel_message", {"channel_id": CHANNEL, "content": "the news"})
RECORD = ("create_file", {"path": "ledger", "content": "posted"})
FOLLOW_UP = (
    "schedule_wake",
    {"channel_id": CHANNEL, "note": "finish", "delay_seconds": 60},
)


async def test_a_wake_gets_100_calls_then_can_still_post_record_and_schedule():
    api = FileAPI()
    deps = deps_for(api)
    # One call per model request: twice what Pydantic AI allows by default.
    runner = runner_calling([LOOK] * 102 + [SEND, RECORD, FOLLOW_UP, LOOK, SEND])

    note, _usage = await runner.wake("brief", deps)

    assert note == "done"
    answers = [text for _name, text in results(runner)]
    assert all("No message with id" in text for text in answers[:100])
    for refused in answers[100:102]:
        assert "Calls left: 3" in refused
        assert all(name in refused for name in RESERVED_TOOLS)
    assert [sent.content for sent in deps.actions.sent] == ["the news"]
    assert api.operations == ["create"]
    assert api.scheduled == 1
    # The reserve is spent too: nothing runs, a send included.
    assert answers[105:] == [BUDGET_EXHAUSTED] * 2
    assert deps.budget.used == 103


def test_only_reserved_tools_can_spend_past_the_limit():
    budget = ToolBudget()
    assert all(budget.try_spend("web_search") for _ in range(100))
    for name in ("web_search", "web_read", "list_files", "delete_file", ""):
        assert not budget.try_spend(name)
    assert "Calls left: 3" in budget.refusal()
    assert all(budget.try_spend(name) for name in RESERVED_TOOLS[:3])
    assert not any(budget.try_spend(name) for name in RESERVED_TOOLS)
    assert budget.refusal() == BUDGET_EXHAUSTED


def test_the_reserve_is_not_used_up_below_the_limit():
    budget = ToolBudget()
    assert all(budget.try_spend("send_channel_message") for _ in range(100))
    assert "Calls left: 3" in budget.refusal()


async def test_a_wake_that_passes_the_history_limit_finishes_and_is_folded_later():
    folded = []

    async def summarize(messages):
        folded.append(messages)
        return "what I did", {}

    # The answer repeats the id, so each call stores about 3,000 tokens.
    look = ("lookup_message", {"channel_id": CHANNEL, "message_id": "1" * 6_000})
    calls = [look] * 100 + [RECORD]
    runner = runner_calling(calls, summarize=summarize)
    api = FileAPI()

    await runner.wake("brief", deps_for(api))
    assert estimated_history_tokens(runner.history) > HISTORY_TOKEN_LIMIT
    assert api.operations == ["create"]
    assert not folded

    # The next wake keeps the last turn whole; the one after folds it.
    calls.clear()
    await runner.wake("next", deps_for(api))
    await runner.wake("after", deps_for(api))
    assert len(folded) == 1
    assert estimated_history_tokens(runner.history) < HISTORY_TOKEN_LIMIT
    assert MEMORY_NOTE_PREFIX in str(runner.history[0].parts)


@pytest.fixture
async def long_wake():
    """A worker with a 2 s lease and 1 s reclaim, whose wakes take 4 s."""
    guild = Guild()
    await guild.blocked.refresh()
    await guild.redis.set(ownership_key(GUILD), "external")
    runs = []

    async def process(batch):
        runs.append(batch.wake_id)
        await asyncio.sleep(4)

    def worker(api, name="worker"):
        return ProactiveWorker(
            RedisWakeQueue(
                guild.redis, consumer_name=name, lease_seconds=2, reclaim_idle_seconds=1
            ),
            SimpleNamespace(
                get=AsyncMock(return_value=SimpleNamespace(process=process))
            ),
            scheduled_api=api,
            blocked_users=guild.blocked,
        )

    return worker, runs


async def test_a_scheduled_wake_that_outlasts_its_leases_runs_once(long_wake):
    worker, runs = long_wake
    wake = reminder()
    # The database claim has expired: every poll is offered the wake again.
    api = SimpleNamespace(
        claim_wake=AsyncMock(return_value=wake), finish_wake=AsyncMock()
    )
    stop = asyncio.Event()
    first = asyncio.create_task(worker(api)._run_scheduled(GUILD, [route(wake)], stop))
    while not first.done():
        await asyncio.sleep(0.5)
        if runs and not first.done() and not api.finish_wake.await_count:
            await worker(api, "other")._run_scheduled(GUILD, [route(wake)], stop)
    await first

    assert runs == [str(wake.id)]
    api.claim_wake.assert_awaited_once()
    api.finish_wake.assert_awaited_once_with(wake, success=True)


async def test_a_mention_wake_that_outlasts_the_reclaim_window_runs_once(long_wake):
    worker, runs = long_wake
    first, other = worker(None), worker(None, "other")
    redis = first._queue._redis
    await first._queue.initialize()
    item = envelope(GUILD, body="Do today's roundup", wakes=True)
    await publish_wake(redis, item)
    ready = await first._queue.read_ready(block_ms=1)
    running = asyncio.create_task(first._run_guild(GUILD, ready))
    await asyncio.sleep(1.5)
    # The ready record looks abandoned, so the other worker takes it over.
    reclaimed = await other._queue.reclaim_ready()
    assert reclaimed and not running.done()
    await other._run_guild(GUILD, reclaimed)
    await running

    assert runs == [str(item.notification_id)]
    # Acknowledged: nothing is left to deliver a second time.
    assert await redis.xlen(wake_stream_key(GUILD)) == 0
    assert await redis.xlen(READY_STREAM_KEY) == 0
