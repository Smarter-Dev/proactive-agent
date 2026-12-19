"""The agent's message-reading tools record which message each line came from.

``channel_history``, ``lookup_message`` and ``skim_messages`` return their
text with a ``message_privacy`` ledger in the tool return's metadata: one
segment per message, with its id, author and whether it was addressed to the
bot. Later reads recheck each segment against the current list.
"""

from __future__ import annotations

import json

from purge_fakes import CHANNEL, GUILD
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from selective_fixture import (
    BOT,
    KAI,
    MENTION,
    MENTION_TEXT,
    NIA,
    NIA_QUESTION,
    NO_PING_REPLY,
    NO_PING_TEXT,
    FakeDiscordServer,
    privacy_list,
)

from proactive_agent.agent import KimiAgentRunner
from proactive_agent.engine import AgentEngine, SkimRunner
from proactive_agent.environment import ChannelEnvironment, InstructionStore
from proactive_agent.message_privacy import (
    MessageFacts,
    ledger_from_metadata,
    ledger_matches,
)
from proactive_agent.parity import ProactiveDeps, build_proactive_agent
from proactive_agent.transcript import BLOCKED_LINE

READS = [
    ("channel_history", {"channel_id": CHANNEL, "limit": 20}),
    ("lookup_message", {"channel_id": CHANNEL, "message_id": MENTION}),
    ("skim_messages", {"channel_id": CHANNEL, "around_message_id": NIA_QUESTION}),
]
SKIM_SUMMARY = "kai asked about async generators\nnia asked about the meetup"


def scripted_reader() -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(m, ModelResponse) for m in messages)
        if step < len(READS):
            name, args = READS[step]
            return ModelResponse(parts=[ToolCallPart(name, args, f"call-{step}")])
        return ModelResponse(parts=[TextPart("stayed quiet")])

    return FunctionModel(respond)


def skim_model() -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(SKIM_SUMMARY)])

    return FunctionModel(respond)


async def wake_reading_the_channel(blocked) -> list[ModelMessage]:
    discord = FakeDiscordServer().client(blocked)
    await discord.identify()
    runner = KimiAgentRunner(
        agent=build_proactive_agent(scripted_reader(), system_prompt="sys"),
        summarize=None,
    )

    def deps_factory(**kwargs):
        return ProactiveDeps(guild_id=GUILD, discord=discord, api=None, **kwargs)

    engine = AgentEngine(
        agent_runner=runner,
        skim=SkimRunner(skim_model()),
        agent_model_id="fake",
        skim_model_id="fake-skim",
        deps_factory=deps_factory,
    )

    async def channel_envs(channel_id: str) -> ChannelEnvironment:
        return ChannelEnvironment(
            visible=await discord.channel_history(channel_id, guild_id=GUILD),
            bot_user_id=BOT,
        )

    await engine.wake(
        notifications=(),
        dropped=0,
        enabled_channels={CHANNEL: "general"},
        instruction_stores={CHANNEL: InstructionStore(seed="seed")},
        channel_envs=channel_envs,
    )
    await discord.close()
    return runner.history


def tool_returns(history: list[ModelMessage]) -> dict[str, ToolReturnPart]:
    return {
        part.tool_name: part
        for message in history
        for part in getattr(message, "parts", ())
        if isinstance(part, ToolReturnPart)
    }


async def test_channel_history_records_one_segment_per_message():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])

    returned = tool_returns(await wake_reading_the_channel(blocked))

    part = returned["channel_history"]
    segments = ledger_from_metadata(part.metadata)
    assert segments is not None
    assert ledger_matches(part.content, segments)
    facts = [segment.messages for segment in segments]
    assert facts[1] == (MessageFacts(MENTION, KAI, addressed=True),)
    assert facts[3] == (MessageFacts(NO_PING_REPLY, KAI, addressed=True),)
    assert facts[4] == (MessageFacts(NIA_QUESTION, NIA, addressed=False),)
    # A message hidden at read time carries no facts, only its blocked line.
    assert facts[0] == ()
    assert part.content.split("\n")[0] == BLOCKED_LINE
    assert MENTION_TEXT in part.content and NO_PING_TEXT in part.content


async def test_lookup_message_records_the_one_message():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])

    part = tool_returns(await wake_reading_the_channel(blocked))["lookup_message"]

    segments = ledger_from_metadata(part.metadata)
    assert [segment.messages for segment in segments] == [
        (MessageFacts(MENTION, KAI, addressed=True),)
    ]
    assert MENTION_TEXT in part.content


async def test_a_skim_summary_is_one_segment_carrying_every_visible_source():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])

    part = tool_returns(await wake_reading_the_channel(blocked))["skim_messages"]

    assert part.content == SKIM_SUMMARY
    (segment,) = ledger_from_metadata(part.metadata)
    assert segment.lines == 2
    source_ids = {facts.message_id for facts in segment.messages}
    assert {MENTION, NO_PING_REPLY, NIA_QUESTION} <= source_ids


async def test_the_ledger_survives_a_storage_round_trip():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])
    history = await wake_reading_the_channel(blocked)

    stored = json.loads(ModelMessagesTypeAdapter.dump_json(history))
    reloaded = ModelMessagesTypeAdapter.validate_python(stored)

    assert tool_returns(reloaded)["channel_history"].metadata == (
        tool_returns(history)["channel_history"].metadata
    )
