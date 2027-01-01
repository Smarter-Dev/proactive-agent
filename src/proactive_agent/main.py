"""Process entry point for the standalone proactive-agent worker."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket

import redis.asyncio as redis

from proactive_agent.agent import (
    KimiAgentRunner,
    build_guild_agent_system_prompt,
    self_compaction_summary,
    wake_shaped_summary,
)
from proactive_agent.api import ApplicationAPI
from proactive_agent.beacon import CapabilityBeacon
from proactive_agent.blocked_users import BlockedUsers
from proactive_agent.capabilities import (
    HandlerAuthor,
    ImageCapabilities,
    MediaReader,
    WebSummarizer,
)
from proactive_agent.config import Settings
from proactive_agent.discord import DiscordREST
from proactive_agent.dream import DreamService
from proactive_agent.engine import AgentEngine, SkimRunner
from proactive_agent.health import HealthServer
from proactive_agent.history import DebouncedHistoryWriter, GuildHistoryRepository
from proactive_agent.idle import IdleHistoryCompactor
from proactive_agent.models import build_model
from proactive_agent.parity import build_proactive_agent
from proactive_agent.purge import PrivacyPurgeConsumer
from proactive_agent.queue import RedisWakeQueue
from proactive_agent.runtime import ActionJournal, GuildRuntime, GuildRuntimeRegistry
from proactive_agent.sender import build_sender
from proactive_agent.worker import ProactiveWorker

logger = logging.getLogger(__name__)


async def run() -> None:
    settings = Settings()
    settings.require_runtime_secrets()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    redis_client = redis.from_url(settings.redis_url, decode_responses=False)
    await redis_client.ping()
    api = ApplicationAPI(
        base_url=settings.api_base_url,
        api_key=settings.proactive_agent_api_key,
    )
    replica_id = f"{socket.gethostname()}-{os.getpid()}"
    blocked_users = BlockedUsers(
        api, redis_client, component="worker", replica_id=replica_id
    )
    discord = DiscordREST(
        bot_token=settings.discord_bot_token,
        blocked_users=blocked_users,
        qubit_user_id=settings.qubit_user_id or None,
        qubit_switched_at=settings.qubit_switched_at,
    )
    sender = build_sender(settings, discord)
    history_repository = GuildHistoryRepository(redis_client, api)
    history_writer = DebouncedHistoryWriter(
        history_repository,
        api,
        debounce_seconds=settings.proactive_history_debounce_seconds,
        blocked_users=blocked_users,
    )
    queue = RedisWakeQueue(
        redis_client,
        consumer_name=f"{socket.gethostname()}-{id(asyncio.current_task())}",
        lease_seconds=settings.proactive_lease_seconds,
        reclaim_idle_seconds=settings.proactive_reclaim_idle_seconds,
    )
    # Keeps the bot's own id, which decides whether a message is addressed
    # to it (smarter-dev #2).
    me = await discord.identify()
    identity = discord.identities.for_prompt(me.get("username") or "the bot")

    async def build_runtime(guild_id: str) -> GuildRuntime:
        guild = await discord.guild(guild_id)
        agent_model = build_model(settings.proactive_agent_model)
        skim_model = build_model(settings.proactive_skim_model)
        system_prompt = build_guild_agent_system_prompt(
            bot_display_name=identity.name,
            bot_user_id=identity.user_id,
            identity_note=identity.note,
            guild_name=guild.get("name") or guild_id,
            guild_id=guild_id,
        )
        agent = build_proactive_agent(agent_model, system_prompt=system_prompt)
        summarize_web = WebSummarizer(
            build_model(settings.proactive_web_summarizer_model),
            fallback_model=build_model(
                settings.proactive_web_summarizer_fallback_model
            ),
        )
        image_capabilities = ImageCapabilities(
            reviewer_model=build_model(settings.proactive_image_reviewer_model),
        )
        media_reader = MediaReader(
            build_model(settings.proactive_media_reader_model),
            image_model=build_model(settings.proactive_media_reader_image_model),
        )
        author_handler = HandlerAuthor(
            api=api,
            model=build_model(settings.proactive_handler_model),
            discord=discord,
        )

        async def summarize(messages):
            return await self_compaction_summary(agent_model, messages)

        runner = KimiAgentRunner(
            agent=agent,
            summarize=summarize,
            model_id=settings.proactive_agent_model,
        )
        engine = AgentEngine(
            agent_runner=runner,
            skim=SkimRunner(skim_model),
            agent_model_id=settings.proactive_agent_model,
            skim_model_id=settings.proactive_skim_model,
            deps_factory=lambda **kwargs: None,
        )
        return GuildRuntime(
            guild_id=guild_id,
            engine=engine,
            history_repository=history_repository,
            history_writer=history_writer,
            api=api,
            discord=discord,
            sender=sender,
            redis=redis_client,
            queue=queue,
            journal=ActionJournal(redis_client),
            bot_user_id=str(me["id"]),
            guild_name=guild.get("name") or guild_id,
            summarize_web=summarize_web,
            image_capabilities=image_capabilities,
            media_reader=media_reader,
            author_handler=author_handler,
            blocked_users=blocked_users,
            render_identity=settings.proactive_dream_enabled,
        )

    runtimes = GuildRuntimeRegistry(build_runtime)
    privacy_purges = PrivacyPurgeConsumer(
        redis_client,
        api,
        queue,
        history_repository,
        history_writer,
        runtimes,
        # The agent's own model rewrites its own memory.
        model=build_model(settings.proactive_agent_model),
        consumer_name=queue.consumer_name,
        blocked_users=blocked_users,
        replica_id=replica_id,
    )
    idle_model = build_model(settings.proactive_agent_model)

    async def idle_summarize(messages):
        return await self_compaction_summary(idle_model, messages)

    async def idle_fold_summarize(guild_id: str, messages, warm: bool):
        # Asked as the guild's own agent asks a wake, so the request reads the
        # wake's cache. A fold that cannot be asked that way (the guild's
        # runtime will not build, the model reaches for a tool) is asked the
        # old way, from the model alone.
        try:
            agent = (await runtimes.get(guild_id)).engine.agent_runner.agent
            return await wake_shaped_summary(agent, messages, warm=warm)
        except Exception as error:
            logger.warning(
                "proactive idle fold fell back to the toolless summary "
                "guild=%s type=%s",
                guild_id,
                type(error).__name__,
            )
            return await idle_summarize(messages)

    idle_compactor = IdleHistoryCompactor(
        redis_client,
        queue,
        history_repository,
        history_writer,
        # The agent's own model writes its own memory, as in a wake.
        summarize=idle_fold_summarize,
        api=api,
        model_id=settings.proactive_agent_model,
        discord=discord,
        blocked_users=blocked_users,
    )

    async def dream_system_prompt(guild_id: str) -> str:
        guild = await discord.guild(guild_id)
        return build_guild_agent_system_prompt(
            bot_display_name=identity.name,
            bot_user_id=identity.user_id,
            identity_note=identity.note,
            guild_name=guild.get("name") or guild_id,
            guild_id=guild_id,
        )

    dream_service = DreamService(
        redis_client,
        queue,
        history_repository,
        history_writer,
        # The agent's own model dreams, in its own history.
        model=idle_model,
        summarize=idle_summarize,
        api=api,
        model_id=settings.proactive_agent_model,
        discord=discord,
        system_prompt_for=dream_system_prompt,
        blocked_users=blocked_users,
        enabled=settings.proactive_dream_enabled,
    )
    worker = ProactiveWorker(
        queue,
        runtimes,
        scheduled_api=api,
        concurrency=settings.proactive_worker_concurrency,
        max_attempts=settings.proactive_max_attempts,
        services=(
            blocked_users,
            privacy_purges,
            idle_compactor,
            dream_service,
            CapabilityBeacon(redis_client),
        ),
        blocked_users=blocked_users,
    )
    health = HealthServer(redis_client, api, port=settings.proactive_health_port)
    await health.start()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop.set)
    try:
        await worker.run(stop)
    finally:
        await health.close()
        await history_writer.close(
            timeout=settings.proactive_history_flush_timeout_seconds
        )
        await sender.close()
        await discord.close()
        await api.close()
        await redis_client.aclose()


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
