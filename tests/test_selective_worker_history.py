"""The worker end to end: what the model is sent, wake after wake.

Kai's mixed history (an aside with a file, a real @mention, a no-ping reply
to the bot, a reply to nia and a plain follow-up) goes through real wakes of
a GuildRuntime: notifications checked with Discord, a channel read, the
history saved through the writer, reloaded from Redis or Postgres, and
replayed to the model. Once kai allows only messages addressed to the bot,
the mention and the no-ping reply are in every later model input and the
other three are in none.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import fakeredis.aioredis
import httpx
import pytest
from purge_fakes import make_runtime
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
    ALLOWED_TEXTS,
    ASIDE,
    ASIDE_FILE,
    ASIDE_SUMMARY_TEXT,
    ASIDE_TEXT,
    BOT,
    CHANNEL,
    GUILD,
    HIDDEN_TEXTS,
    KAI,
    LEGACY_MENTION,
    LEGACY_NO_PING,
    LEGACY_SUMMARY,
    MENTION,
    MENTION_TEXT,
    NIA,
    NIA_QUESTION,
    NIA_TEXT,
    NO_PING_REPLY,
    SUMMARY_TEXT,
    FakeDiscordServer,
    ListAPI,
    discord_records,
    envelope,
    legacy_brief,
    mention_envelope,
    no_ping_envelope,
    stored_channel_read,
    summary_envelope,
    switch_list,
    without_reply_previews,
)

from proactive_agent.agent import KimiAgentRunner
from proactive_agent.blocked_users import BlockedUsers
from proactive_agent.engine import AgentEngine, SkimRunner
from proactive_agent.history import (
    DebouncedHistoryWriter,
    GuildHistoryRepository,
    build_snapshot,
)
from proactive_agent.keys import history_key, legacy_history_key
from proactive_agent.parity import build_proactive_agent
from proactive_agent.queue import StreamNotification, WakeBatch

NIA_MENTION_BODY = (
    f"You were @mentioned by nia (username nia, id {NIA}) in message "
    f"id={NIA_QUESTION} (sent_at=2026-12-18T10:05:00Z):\n> {NIA_TEXT}"
)


class WorkerDiscord(FakeDiscordServer):
    """The fixture's Discord, also answering the runtime's channel reads."""

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        channel = {"id": CHANNEL, "name": "general", "type": 0, "guild_id": GUILD}
        if path == f"/api/v10/channels/{CHANNEL}":
            self.requests.append(path)
            return httpx.Response(200, json=channel)
        if path == f"/api/v10/guilds/{GUILD}/channels":
            self.requests.append(path)
            return httpx.Response(200, json=[channel])
        return super().handler(request)


class Guild:
    """One guild's stores (Redis, the application API) and its list; each
    ``worker()`` is a fresh process that loads the history from them."""

    def __init__(self, records: dict[str, dict] | None = None):
        self.redis = fakeredis.aioredis.FakeRedis()
        self.api = ListAPI()
        self.api.addenda[GUILD] = {CHANNEL: ""}
        self.api.blocked = {"revision": 1, "user_ids": []}
        self.blocked = BlockedUsers(self.api, self.redis)
        self.records = records

    async def set_list(self, **listing) -> None:
        await switch_list(self.blocked, self.api, **listing)

    async def worker(self) -> Worker:
        await self.blocked.refresh()
        return await Worker.start(self)


class Worker:
    """A GuildRuntime with a real engine whose model records its input; on
    its first call of a wake it reads the channel when asked to."""

    def __init__(self, guild: Guild, runtime, writer, discord):
        self.guild = guild
        self.runtime = runtime
        self.writer = writer
        self.discord = discord
        self.model_calls: list[list[ModelMessage]] = []
        self.read_channel = False

    @classmethod
    async def start(cls, guild: Guild) -> Worker:
        repository = GuildHistoryRepository(guild.redis, guild.api)
        writer = DebouncedHistoryWriter(
            repository, guild.api, debounce_seconds=0, blocked_users=guild.blocked
        )
        runtime = make_runtime(guild.redis, guild.api, repository, writer)
        discord = WorkerDiscord(guild.records).client(guild.blocked)
        await discord.identify()
        worker = cls(guild, runtime, writer, discord)
        model = FunctionModel(worker.respond)
        runtime.engine = AgentEngine(
            agent_runner=KimiAgentRunner(
                agent=build_proactive_agent(model, system_prompt="s"),
                summarize=None,
            ),
            skim=SkimRunner(model),
            agent_model_id="fake",
            skim_model_id="fake",
            deps_factory=None,
        )
        runtime.discord = discord
        runtime.bot_user_id = BOT
        runtime.blocked_users = guild.blocked
        runtime.image_capabilities = SimpleNamespace(review=None, generate=None)
        runtime.queue = SimpleNamespace()
        return worker

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.model_calls.append(list(messages))
        current = messages[-1]
        answered = any(isinstance(part, ToolReturnPart) for part in current.parts)
        if self.read_channel and not answered:
            return ModelResponse(
                parts=[ToolCallPart("channel_history", {"channel_id": CHANNEL}, "c1")]
            )
        return ModelResponse(parts=[TextPart("stayed quiet")])

    async def wake(self, *envelopes, read_channel: bool = False) -> str:
        """One wake on these notifications, saved to Redis and Postgres;
        everything the model was sent in it, as stored JSON."""
        self.model_calls = []
        self.read_channel = read_channel
        waking = [
            StreamNotification(stream_id=f"{index}-0", envelope=item)
            for index, item in enumerate(envelopes, 1)
        ]
        await self.runtime.process(
            WakeBatch(
                guild_id=GUILD,
                wake_id="w",
                ready_ids=[],
                waking=waking,
                pending=[],
                dropped=0,
            )
        )
        await self.writer.flush(GUILD)
        return ModelMessagesTypeAdapter.dump_json(
            [message for call in self.model_calls for message in call]
        ).decode()

    async def stop(self) -> None:
        await self.writer.close()
        await self.discord.close()


def nia_mention():
    return envelope("mention", NIA_MENTION_BODY, (NIA_QUESTION,))


def kais_wake() -> tuple:
    """Kai's mention and no-ping reply, a summary written from them, and a
    summary of the aside."""
    return (
        mention_envelope(),
        no_ping_envelope(),
        summary_envelope((MENTION, NO_PING_REPLY), (MENTION, NO_PING_REPLY)),
        summary_envelope((ASIDE,), (ASIDE,), text=ASIDE_SUMMARY_TEXT),
    )


def assert_only_the_allowed(model_input: str) -> None:
    for allowed in ALLOWED_TEXTS:
        assert json.dumps(allowed)[1:-1] in model_input, allowed
    for hidden in (*HIDDEN_TEXTS, ASIDE_SUMMARY_TEXT):
        assert json.dumps(hidden)[1:-1] not in model_input, hidden


def contains(model_input: str, text: str) -> bool:
    return json.dumps(text)[1:-1] in model_input


@pytest.mark.parametrize(
    "records",
    [discord_records(), without_reply_previews(discord_records())],
    ids=["reply-previews", "reply-author-fetched"],
)
async def test_selective_from_the_start_across_wakes_saves_and_reloads(records):
    guild = Guild(records)
    await guild.set_list(directed_only_user_ids=[KAI])
    first = await guild.worker()

    kai_input = await first.wake(*kais_wake(), read_channel=True)
    nia_input = await first.wake(nia_mention())
    await first.stop()
    reloaded = await guild.worker()
    reloaded_input = await reloaded.wake(nia_mention())
    await reloaded.stop()

    for model_input in (kai_input, nia_input, reloaded_input):
        assert_only_the_allowed(model_input)
        assert contains(model_input, SUMMARY_TEXT)
        assert contains(model_input, NIA_TEXT)


async def test_tightening_to_selective_keeps_the_mention_and_the_no_ping_reply():
    guild = Guild()
    first = await guild.worker()
    everything = await first.wake(*kais_wake(), read_channel=True)
    await first.stop()
    # The worker's channel read never names a file; the summary of the aside
    # is how the lease scan reached the model.
    assert contains(everything, ASIDE_TEXT)
    assert contains(everything, ASIDE_SUMMARY_TEXT)
    assert not contains(everything, ASIDE_FILE)

    await guild.set_list(directed_only_user_ids=[KAI])
    second = await guild.worker()
    after_switch = await second.wake(nia_mention())
    again = await second.wake(nia_mention())
    await second.stop()

    assert_only_the_allowed(after_switch)
    assert_only_the_allowed(again)
    stored = json.dumps(guild.api.durable[GUILD].history)
    for hidden in HIDDEN_TEXTS:
        assert json.dumps(hidden)[1:-1] not in stored, hidden


async def test_widening_again_does_not_bring_hidden_messages_back():
    guild = Guild()
    await guild.set_list(directed_only_user_ids=[KAI])
    first = await guild.worker()
    await first.wake(*kais_wake(), read_channel=True)
    await first.stop()

    await guild.set_list()
    second = await guild.worker()
    widened = await second.wake(nia_mention())
    await second.stop()

    assert_only_the_allowed(widened)


async def test_a_full_block_removes_every_message_of_the_member():
    guild = Guild()
    await guild.set_list(directed_only_user_ids=[KAI])
    first = await guild.worker()
    await first.wake(*kais_wake(), read_channel=True)
    await first.stop()

    await guild.set_list(user_ids=[KAI])
    second = await guild.worker()
    blocked = await second.wake(nia_mention())
    await second.stop()

    for text in (*ALLOWED_TEXTS, *HIDDEN_TEXTS, SUMMARY_TEXT):
        assert not contains(blocked, text), text
    assert KAI not in blocked
    assert contains(blocked, NIA_TEXT)


async def test_messages_from_before_an_opt_in_stay_hidden_even_when_addressed():
    """Kai opted out, then back in to addressed messages only: everything
    written before opting back in stays hidden, the mention included."""
    guild = Guild()
    await guild.set_list(
        directed_only_user_ids=[KAI],
        read_from={KAI: "2026-12-19T00:00:00+00:00"},
    )
    worker = await guild.worker()

    model_input = await worker.wake(*kais_wake(), read_channel=True)
    await worker.stop()

    for text in (*ALLOWED_TEXTS, *HIDDEN_TEXTS, SUMMARY_TEXT):
        assert not contains(model_input, text), text
    assert contains(model_input, NIA_TEXT)


async def test_a_summary_queued_before_a_source_became_hidden_is_withheld():
    """Queued while kai allowed everything, read after kai tightened."""
    guild = Guild()
    queued = summary_envelope((ASIDE,), (ASIDE,), text=ASIDE_SUMMARY_TEXT)
    await guild.set_list(directed_only_user_ids=[KAI])
    worker = await guild.worker()

    model_input = await worker.wake(queued, mention_envelope())
    await worker.stop()

    assert not contains(model_input, ASIDE_SUMMARY_TEXT)
    assert contains(model_input, MENTION_TEXT)


# -- older snapshots restored after a Redis miss --------------------------------


async def test_a_ledgered_postgres_snapshot_restored_after_a_redis_miss():
    """Written while kai allowed everything; restored from Postgres after
    kai tightened."""
    guild = Guild()
    first = await guild.worker()
    await first.wake(*kais_wake(), read_channel=True)
    await first.stop()
    await guild.redis.delete(history_key(GUILD))

    await guild.set_list(directed_only_user_ids=[KAI])
    restored = await guild.worker()
    model_input = await restored.wake(nia_mention())
    await restored.stop()

    assert_only_the_allowed(model_input)
    assert contains(model_input, NIA_TEXT)


async def pre_ledger_history() -> list[dict]:
    """A wake saved by a worker from before ledgers: an unledgered brief
    with kai's mention, no-ping reply and a summary of the aside, then an
    unledgered read of the whole channel."""
    no_rules, _api = await privacy_list_for_saving()
    brief = legacy_brief(LEGACY_MENTION, LEGACY_NO_PING, LEGACY_SUMMARY)
    read = await stored_channel_read(no_rules, ledgered=False)
    answer = json.loads(
        ModelMessagesTypeAdapter.dump_json(
            [ModelResponse(parts=[TextPart("answered kai")])]
        )
    )
    return [*brief, *read, *answer]


async def privacy_list_for_saving():
    api = ListAPI()
    api.blocked = {"revision": 1, "user_ids": []}
    blocked = BlockedUsers(api, fakeredis.aioredis.FakeRedis())
    assert await blocked.refresh()
    return blocked, api


async def test_a_pre_ledger_postgres_snapshot_is_rechecked_with_discord():
    guild = Guild()
    guild.api.durable[GUILD] = build_snapshot(
        GUILD, await pre_ledger_history(), revision=2
    )
    await guild.set_list(directed_only_user_ids=[KAI])

    restored = await guild.worker()
    model_input = await restored.wake(nia_mention())
    saved_again = await restored.wake(nia_mention())
    await restored.stop()

    assert_only_the_allowed(model_input)
    assert_only_the_allowed(saved_again)


# -- the embedded bot's history, imported ---------------------------------------


@pytest.mark.parametrize(
    "metadata",
    [None, {"message_privacy": "not a ledger"}],
    ids=["missing-metadata", "invalid-metadata"],
)
async def test_the_embedded_bots_history_is_imported_and_saved_twice(metadata):
    guild = Guild()
    legacy = await pre_ledger_history()
    for message in legacy:
        for part in message["parts"]:
            if part.get("part_kind") == "tool-return":
                part["metadata"] = metadata
    await guild.redis.set(legacy_history_key(GUILD), json.dumps(legacy))
    await guild.set_list(directed_only_user_ids=[KAI])

    importer = await guild.worker()
    imported = await importer.wake(nia_mention())
    saved_twice = await importer.wake(nia_mention())
    await importer.stop()
    reloaded = await guild.worker()
    after_reload = await reloaded.wake(nia_mention())
    await reloaded.stop()

    for model_input in (imported, saved_twice, after_reload):
        assert_only_the_allowed(model_input)
        assert contains(model_input, NIA_TEXT)
