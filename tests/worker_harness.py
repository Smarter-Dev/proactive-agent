"""A worker process for end-to-end tests: a GuildRuntime with a real
engine over fakeredis, the fake application API and a simulated Discord. The
model is a stand-in that records everything it is sent."""

from __future__ import annotations

from types import SimpleNamespace

import fakeredis.aioredis
import httpx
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
    BOT,
    CHANNEL,
    GUILD,
    FakeDiscordServer,
    ListAPI,
    switch_list,
)

from proactive_agent.agent import KimiAgentRunner
from proactive_agent.blocked_users import BlockedUsers
from proactive_agent.engine import AgentEngine, SkimRunner
from proactive_agent.history import DebouncedHistoryWriter, GuildHistoryRepository
from proactive_agent.parity import build_proactive_agent
from proactive_agent.queue import StreamNotification, WakeBatch

TEXT_CHANNEL = {"id": CHANNEL, "name": "general", "type": 0, "guild_id": GUILD}


class WorkerDiscord(FakeDiscordServer):
    """The fixture's Discord, also answering the runtime's channel reads:
    the fixture channel is ``channel`` (a text channel unless given), and
    the guild lists ``listed_channels`` (that channel unless given; a
    thread is never listed). It fails with a server error for each message
    in ``failing_message_ids``."""

    def __init__(
        self,
        records: dict[str, dict] | None = None,
        failing_message_ids: frozenset[str] = frozenset(),
        channel: dict = TEXT_CHANNEL,
        listed_channels: list[dict] | None = None,
    ):
        super().__init__(records)
        self.failing_message_ids = failing_message_ids
        self.channel = channel
        self.listed_channels = [channel] if listed_channels is None else listed_channels

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.rsplit("/", 1)[-1] in self.failing_message_ids:
            self.requests.append(path)
            return httpx.Response(500, json={})
        if path == f"/api/v10/channels/{CHANNEL}":
            self.requests.append(path)
            return httpx.Response(200, json=self.channel)
        if path == f"/api/v10/guilds/{GUILD}/channels":
            self.requests.append(path)
            return httpx.Response(200, json=self.listed_channels)
        return super().handler(request)


class Guild:
    """One guild's stores (Redis, the application API) and its list; each
    ``worker()`` is a fresh process that loads the history from them."""

    def __init__(
        self,
        records: dict[str, dict] | None = None,
        failing_message_ids: frozenset[str] = frozenset(),
        channel: dict = TEXT_CHANNEL,
        listed_channels: list[dict] | None = None,
    ):
        self.redis = fakeredis.aioredis.FakeRedis()
        self.api = ListAPI()
        self.api.addenda[GUILD] = {CHANNEL: ""}
        self.api.blocked = {"revision": 1, "user_ids": []}
        self.blocked = BlockedUsers(self.api, self.redis)
        self.records = records
        self.failing_message_ids = failing_message_ids
        self.channel = channel
        self.listed_channels = listed_channels

    async def set_list(self, **listing) -> None:
        await switch_list(self.blocked, self.api, **listing)

    async def worker(self) -> Worker:
        await self.blocked.refresh()
        return await Worker.start(self)


def first_tool_call(read_channel: bool, list_channels: bool) -> ToolCallPart | None:
    if read_channel:
        return ToolCallPart("channel_history", {"channel_id": CHANNEL}, "c1")
    if list_channels:
        return ToolCallPart("list_channels", {}, "c1")
    return None


class Worker:
    """A GuildRuntime with a real engine whose model records its input; on
    its first call of a wake it reads the channel, or lists its channels,
    when asked to."""

    def __init__(self, guild: Guild, runtime, writer, discord):
        self.guild = guild
        self.runtime = runtime
        self.writer = writer
        self.discord = discord
        self.model_calls: list[list[ModelMessage]] = []
        self.first_tool_call: ToolCallPart | None = None

    @classmethod
    async def start(cls, guild: Guild) -> Worker:
        repository = GuildHistoryRepository(guild.redis, guild.api)
        writer = DebouncedHistoryWriter(
            repository, guild.api, debounce_seconds=0, blocked_users=guild.blocked
        )
        runtime = make_runtime(guild.redis, guild.api, repository, writer)
        discord = WorkerDiscord(
            guild.records,
            guild.failing_message_ids,
            guild.channel,
            guild.listed_channels,
        ).client(guild.blocked)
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
        if self.first_tool_call is not None and not answered:
            return ModelResponse(parts=[self.first_tool_call])
        return ModelResponse(parts=[TextPart("stayed quiet")])

    async def wake(
        self, *envelopes, read_channel: bool = False, list_channels: bool = False
    ) -> str:
        """One wake on these notifications, saved to Redis and Postgres;
        everything the model was sent in it, as stored JSON."""
        self.model_calls = []
        self.first_tool_call = first_tool_call(read_channel, list_channels)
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
