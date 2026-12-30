"""One persistent, isolated proactive agent runtime per Discord guild."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4

from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)

from proactive_agent.agent import (
    OPERATING_POLICY_BRIEF,
    RECIPE_CHANNEL_HINT,
    strip_claude_thinking,
)
from proactive_agent.brief import Channels, memory_changes, recipe_changes, told
from proactive_agent.channel_labels import (
    HIDDEN_POST_TITLE,
    THREAD_CHANNEL_TYPES,
    title_hidden,
    withhold_unshown_channel_names,
)
from proactive_agent.channel_mentions import channel_names, link_parts, names_a_channel
from proactive_agent.cleared_names import ClearedNames
from proactive_agent.contracts import ControlCommand, NotificationEnvelope
from proactive_agent.discord import DiscordRESTError
from proactive_agent.engine import AgentEngine
from proactive_agent.environment import ChannelEnvironment, InstructionStore
from proactive_agent.errors import exception_trace
from proactive_agent.history import (
    DebouncedHistoryWriter,
    GuildHistoryRepository,
    HistoryUnavailableError,
    StaleHistoryError,
)
from proactive_agent.keys import (
    checkpoint_key,
    control_stream_key,
    history_invalid_key,
    history_key,
    purge_epoch_key,
)
from proactive_agent.legacy_recheck import recheck_unledgered_reads
from proactive_agent.message_privacy import LedgeredText
from proactive_agent.notification_privacy import (
    REBUILT_PER_MESSAGE_KINDS,
    CheckedNotification,
    check_notifications,
    render_checked_notifications,
)
from proactive_agent.optout_gate import (
    SNOWFLAKE_PATTERN,
    names_blocked_user,
    scrub_blocked_ids,
    scrub_history,
    scrub_memory,
)
from proactive_agent.parity import ProactiveDeps
from proactive_agent.queue import RedisWakeQueue, WakeBatch
from proactive_agent.recipes import (
    channel_ids_in,
    format_opened_recipe,
    opened_recipes,
    recipe_channel_ids,
    recipe_notices,
    render_recipe_block,
)
from proactive_agent.response_fitting import split_for_discord
from proactive_agent.scheduled import wake_brief
from proactive_agent.sender import DiscordSender, QubitSendRefused
from proactive_agent.types import ActivationResult

logger = logging.getLogger(__name__)

MEMORY_REFRESH_SECONDS = 3600
# The recipe list (#267) refreshes on the memory's cadence, and on every wake
# while a recipe is open in the history, so an admin's edit is noticed at the
# next wake.
RECIPE_REFRESH_SECONDS = MEMORY_REFRESH_SECONDS
# The guild's channel names, for turning "#name" in a reply into a mention.
# They are read again this often, sooner after a read that failed, and a read
# is given up after the timeout. Replies never wait for one.
CHANNEL_NAMES_REFRESH_SECONDS = 300
CHANNEL_NAMES_RETRY_SECONDS = 60
CHANNEL_NAMES_TIMEOUT_SECONDS = 20
# One round trip at wake start: the guild's purge epoch and the revision of
# the v1 history snapshot (matched as text, never decoding the history).
_STORE_STATE_LUA = """
local epoch = redis.call('GET', KEYS[1]) or ''
local current = redis.call('GET', KEYS[2])
local revision = ''
if current then
  revision = string.match(current, '"revision":(%d+)') or ''
end
local invalid = tostring(redis.call('EXISTS', KEYS[3]))
return {epoch, revision, invalid}
"""
HISTORY_FETCH_LIMIT = 60
# One dropped wake is worth saying out loud; a broken model or a poisoned
# history would otherwise repeat it every few minutes for hours.
FAILURE_NOTICE_INTERVAL_SECONDS = 6 * 60 * 60
FAILURE_NOTICE_ERROR_LIMIT = 1500
# Whole-forum support (#248): GUILD_FORUM and GUILD_MEDIA. A forum's posts
# are threads (THREAD_CHANNEL_TYPES), as are the threads of a text or
# announcement channel (#529). A thread never moves, so its parent is
# remembered.
FORUM_CHANNEL_TYPES = frozenset({15, 16})
PRIVATE_THREAD_TYPE = 12
FORUM_PARENT_CACHE_MAX_ENTRIES = 10_000


# Shown instead of the title of a post whose author opted out: their words
# never reach a model, and a post's title is theirs.


def thread_title(
    post: dict, blocked_users=None, *, fallback: str = "untitled post"
) -> str:
    """A thread's title as a model may see it (title_hidden)."""
    if title_hidden(post, blocked_users):
        return HIDDEN_POST_TITLE
    return post.get("name") or post.get("id") or fallback


def thread_label(post: dict, parent: dict, blocked_users=None) -> str:
    """How the agent sees a thread of a text or announcement channel among
    its channels: its title, hidden when its author opted out, and its
    channel."""
    parent_name = parent.get("name") or parent.get("id") or "channel"
    return f"{thread_title(post, blocked_users)} (thread in #{parent_name})"


def forum_post_label(post: dict, forum: dict, blocked_users=None) -> str:
    """How the agent sees a forum post among its channels: its title, its
    forum, and its applied tag names. ``blocked_users`` hides the title of
    an opted-out author's post."""
    tag_names = {
        str(tag.get("id")): tag.get("name") for tag in forum.get("available_tags") or ()
    }
    tags = [
        tag_names[str(tag_id)]
        for tag_id in post.get("applied_tags") or ()
        if tag_names.get(str(tag_id))
    ]
    tag_text = f"; tags: {', '.join(tags)}" if tags else ""
    title = thread_title(post, blocked_users)
    forum_name = forum.get("name") or forum.get("id") or "forum"
    return f"{title} (post in forum #{forum_name}{tag_text})"


# channel_details (#278): a channel's own text, read on demand. Discord
# allows a 4,096-character forum guideline; past this it is cut, and says so.
CHANNEL_TEXT_MAX_CHARS = 4_000
CHANNEL_KINDS = {
    0: "text channel",
    2: "voice channel",
    5: "announcement channel",
    10: "announcement thread",
    11: "thread",
    12: "private thread",
    13: "stage channel",
    15: "forum",
    16: "media channel",
}


def _capped(text: str | None) -> str:
    text = (text or "").strip()
    if len(text) <= CHANNEL_TEXT_MAX_CHARS:
        return text
    cut = len(text) - CHANNEL_TEXT_MAX_CHARS
    return f"{text[:CHANNEL_TEXT_MAX_CHARS]}\n[cut here: {cut} more characters]"


def _tag_names(forum: dict, tag_ids=None) -> list[str]:
    names = {
        str(tag.get("id")): tag.get("name") for tag in forum.get("available_tags") or ()
    }
    ids = names if tag_ids is None else [str(tag_id) for tag_id in tag_ids]
    return [names[tag_id] for tag_id in ids if names.get(tag_id)]


def _channel_detail_lines(channel: dict, parent: dict | None, blocked_users) -> str:
    kind = channel.get("type")
    in_forum = parent is not None and parent.get("type") in FORUM_CHANNEL_TYPES
    name = channel.get("name") or channel.get("id")
    if kind in THREAD_CHANNEL_TYPES and title_hidden(channel, blocked_users):
        name = HIDDEN_POST_TITLE
    label = "forum post" if in_forum else CHANNEL_KINDS.get(kind, "channel")
    lines = [f"#{name} (channel_id {channel.get('id')}): {label}"]
    if kind in FORUM_CHANNEL_TYPES:
        guidelines = _capped(channel.get("topic"))
        lines.append(f"Guidelines:\n{guidelines}" if guidelines else "Guidelines: none")
        lines.append(f"Tags: {', '.join(_tag_names(channel)) or 'none'}")
    elif in_forum:
        tags = _tag_names(parent, channel.get("applied_tags") or ())
        lines.append(f"Tags: {', '.join(tags) or 'none'}")
    elif kind not in THREAD_CHANNEL_TYPES:
        description = _capped(channel.get("topic"))
        lines.append(
            f"Description:\n{description}" if description else "Description: none"
        )
    return "\n".join(lines)


def channel_details_text(
    channel: dict, parent: dict | None = None, blocked_users=None
) -> str:
    """What channel_details returns: the channel, then its parent if any,
    without opted-out members' ids."""
    text = _channel_detail_lines(channel, parent, blocked_users)
    if parent is not None:
        heading = "In forum" if parent.get("type") in FORUM_CHANNEL_TYPES else "In"
        text += f"\n\n{heading}:\n" + _channel_detail_lines(parent, None, blocked_users)
    return scrub_blocked_ids(text, blocked_users)


# Channels an enabled recipe names (#278): the agent may post there and
# read their details, never watch them. Text channels and threads only.
POSTABLE_CHANNEL_TYPES = frozenset({0, 5, 10, 11, 12})
RECIPE_CHANNEL_CACHE_MAX_ENTRIES = 1_000


def failure_notice_text(error_type: str) -> str:
    """The single message a guild sees when a wake is given up on.

    It names the exception type only: a provider error's message can quote
    the prompt, and so other channels' messages.
    """
    detail = error_type.replace("```", "'''")[:FAILURE_NOTICE_ERROR_LIMIT]
    return (
        "\u26a0\ufe0f I hit an error while waking up and gave up on that wake "
        "after several retries, so I may have missed something here. This one "
        "needs a look at my logs.\n"
        f"```{detail}```\n"
        "I'll stay quiet about any further failures for the next 6 hours."
    )


def _decode_or_none(value) -> str | None:
    if value is None or value in (b"", ""):
        return None
    return value.decode() if isinstance(value, bytes) else str(value)


def render_memory_block(
    memory: dict | None, blocked_users=None, *, identity: bool = False
) -> str:
    """The memory prompt block; blocked users' ids are scrubbed first.

    ``identity`` adds the personality and behavior blocks, which the worker has
    not rendered until now; it follows ``PROACTIVE_DREAM_ENABLED`` so a deploy
    changes nothing the agent sees until the flag flips.
    """
    memory = scrub_memory(memory, blocked_users)
    if not memory or memory.get("memory_enabled") is False:
        return ""
    sections = []
    # The web has long returned behavior and personality too; the worker did
    # not render them. The durable blocks lead, most stable first.
    for key, label in (
        ("personality", "PERSONALITY (who you are here)"),
        ("behavior", "BEHAVIOR (what you've learned about how to act here)"),
        (
            "facts",
            "FACTS (what is true about you, your setup and this server, "
            "including what the owner or an admin decided)",
        ),
    ):
        if key in ("personality", "behavior") and not identity:
            continue
        if memory.get(key):
            sections.append(f"{label}:\n{memory[key]}")
    content = memory.get("content")
    if content:
        stamp = (
            f" (dreamed {memory['updated_at'][:10]})"
            if memory.get("updated_at")
            else ""
        )
        sections.append(f"GUILD MEMORY{stamp}:\n{content}")
    notes = memory.get("notes") or ()
    if notes:
        lines = "\n".join(
            f"- [{note.get('channel_name') or note.get('channel_id') or 'somewhere'}] "
            f"{note.get('content', '')}"
            for note in notes
        )
        sections.append(f"NOTES YOU KEPT TODAY:\n{lines}")
    if not sections:
        return ""
    return "YOUR MEMORY (refreshed at most hourly):\n" + "\n\n".join(sections)


class ActionJournal:
    """Best-effort idempotency checkpoints for one wake's Discord actions."""

    def __init__(self, redis_client):
        self._redis = redis_client

    async def completed(self, guild_id: str, wake_id: str, action_id: str) -> bool:
        return bool(
            await self._redis.hexists(checkpoint_key(guild_id, wake_id), action_id)
        )

    async def record(
        self,
        guild_id: str,
        wake_id: str,
        action_id: str,
        result_id: str,
    ) -> None:
        key = checkpoint_key(guild_id, wake_id)
        async with self._redis.pipeline(transaction=True) as pipeline:
            pipeline.hset(key, action_id, result_id)
            pipeline.expire(key, 7 * 24 * 60 * 60)
            await pipeline.execute()


def _attempt_id(batch: WakeBatch) -> str:
    """The ledger id of one attempt at a wake. A failed wake is retried
    under the same wake id and runs the model again, which is new spend, so
    each attempt reports under its own id; a re-sent report of one attempt
    is still one row."""
    return f"{batch.wake_id}:{uuid4().hex[:16]}"


# What woke the agent, by the kind of notification that did. A mention and a
# reply are the member's; a watcher summary is the watcher's decision to wake
# (Jev in production: its own ledger row says which model). The rest keep
# their kind.
_TRIGGER_BY_KIND = {
    "mention": "mention",
    "reply_to_bot": "reply",
    "watcher_summary": "watcher",
}


# The web keeps at most this many ids per list; a longer list would make it
# drop the whole report. The first notification id is the wake id, so it
# always survives the cut.
_WAKE_REPORT_ID_LIMIT = 100


def _wake_report(
    batch: WakeBatch, result: ActivationResult | None, outcome: str
) -> dict:
    """What woke this wake and what it did, for the usage ledger (#528).

    Ids, kinds and counts only: no message text, names or tool arguments.
    ``wake_id`` and ``notification_ids`` are the join keys to the bot's
    watcher row. Without a ``result`` (a wake that raised) the activity keys
    are left out rather than reported as zero.
    """
    waking = [item.envelope for item in batch.waking]
    report: dict = {
        "wake_id": batch.wake_id,
        "outcome": outcome,
        "triggers": sorted({_TRIGGER_BY_KIND.get(e.kind, e.kind) for e in waking}),
        "channel_ids": sorted({e.channel_id for e in waking})[:_WAKE_REPORT_ID_LIMIT],
        "notification_ids": [str(e.notification_id) for e in waking][
            :_WAKE_REPORT_ID_LIMIT
        ],
    }
    if batch.scheduled:
        report["triggers"] = ["scheduled"]
        report["channel_ids"] = [batch.scheduled.channel_id]
    if result is not None:
        details = result.details or {}
        report["tool_calls"] = dict(
            (details.get("agent") or {}).get("tool_calls_by_name") or {}
        )
        report["reactions"] = len(result.reactions)
        report["memory_edits"] = int(details.get("watch_instruction_updates") or 0)
    return report


def _usage_entries(usage_by_model: dict[str, dict] | None) -> list[dict]:
    return [
        {
            "model_id": model_id,
            "operation": "agent",
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "cache_read_tokens": usage.get("cache_read_tokens", 0),
            "cache_write_tokens": usage.get("cache_write_tokens", 0),
            # Each request's own counts: the ledger prices each on its own.
            **(
                {"requests": usage["requests"]}
                if usage.get("requests") is not None
                else {}
            ),
        }
        for model_id, usage in (usage_by_model or {}).items()
    ]


@dataclass
class GuildRuntime:
    guild_id: str
    engine: AgentEngine
    history_repository: GuildHistoryRepository
    history_writer: DebouncedHistoryWriter
    api: object
    discord: object
    redis: object
    queue: RedisWakeQueue
    journal: ActionJournal
    bot_user_id: str
    guild_name: str
    summarize_web: object
    image_capabilities: object
    media_reader: object
    author_handler: object
    history_loaded: bool = False
    history_revision: int = 0
    memory_block: str = ""
    memory_refreshed_at: float = 0
    # The guild's enabled recipes as last listed; None until a list call
    # succeeds (an application without recipes lists none).
    recipe_listing: dict | None = None
    recipe_block: str = ""
    recipes_refreshed_at: float = 0
    # The guild's purge-epoch value the in-RAM history was loaded under.
    purge_epoch: str | None = None
    store_synced: bool = False
    # Anything with is_blocked(user_id); notification bodies naming a
    # blocked user's id never reach the brief. None blocks nobody.
    blocked_users: object = None
    # Whether the memory block carries personality and behavior; set from
    # PROACTIVE_DREAM_ENABLED.
    render_identity: bool = False
    # Channel id -> its parent's id (a forum, or a text or announcement
    # channel), or None when it is not a thread.
    thread_parents: OrderedDict = field(default_factory=OrderedDict)
    # Id -> whether it is a text channel of this guild, for ids found in
    # recipes; a 404 is remembered, other refusals are asked again.
    recipe_channel_checks: OrderedDict = field(default_factory=OrderedDict)
    # The guild's (name, id) channel pairs as last read from Discord, for the
    # mentions in replies; None until a read succeeds. A reply uses what is
    # here and never waits for a read.
    channel_names: list | None = None
    channel_names_due_at: float = 0
    channel_names_read: asyncio.Task | None = None
    # Posts what members see; ``discord`` reads and closes posts. Without one
    # everything is the existing bot.
    sender: DiscordSender | None = None

    @property
    def posts(self) -> DiscordSender:
        return self.sender or DiscordSender(self.discord)

    @property
    def cleared_names(self) -> ClearedNames:
        return ClearedNames(self.redis, self.guild_id, self.blocked_users)

    async def process(self, batch: WakeBatch) -> ActivationResult:
        scheduled = batch.scheduled
        if batch.guild_id != self.guild_id or (
            scheduled and scheduled.guild_id != self.guild_id
        ):
            raise ValueError("wake batch crossed guild runtime boundary")
        self._read_channel_names_when_due()
        await self._sync_with_store()
        enabled_rows = await self.api.list_enabled_channels(self.guild_id)
        enabled_channels: dict[str, str] = {}
        instruction_stores: dict[str, InstructionStore] = {}
        persisted_addenda: dict[str, str] = {}
        # An enabled forum's posts are the channels; the agent never acts in
        # the forum itself, and its watch instructions are every post's.
        forums: dict[str, dict] = {}
        # Every enabled row's channel as fetched, for channel_details.
        fetched_channels: dict[str, dict] = {}
        notifications = self._without_blocked(batch.notifications)
        for row in enabled_rows:
            channel = await self.discord.channel(row.channel_id)
            fetched_channels[row.channel_id] = channel
            channel_name = channel.get("name") or row.channel_id
            if channel.get("type") in THREAD_CHANNEL_TYPES:
                # A thread's name is its author's.
                channel_name = thread_title(
                    channel, self.blocked_users, fallback=row.channel_id
                )
            if row.is_forum or channel.get("type") in FORUM_CHANNEL_TYPES:
                forums[row.channel_id] = channel
            else:
                enabled_channels[row.channel_id] = channel_name
            store = InstructionStore.from_stored(
                OPERATING_POLICY_BRIEF, row.watch_addendum
            )
            persisted_addenda[row.channel_id] = store.to_stored()
            for expired in store.prune_expired(now=datetime.now(UTC)):
                notifications.append(
                    self._local_notification(
                        batch,
                        kind="instruction_expired",
                        channel_id=row.channel_id,
                        channel_name=channel_name,
                        body=(
                            f"Watch instruction {expired.instruction_id} expired: "
                            f'"{expired.text}"'
                        ),
                    )
                )
            instruction_stores[row.channel_id] = store
        # Before any of these names can be saved (channel_labels).
        await self.cleared_names.record(fetched_channels.values())

        # The enabled rows' text channels, before any thread joins them.
        row_channels = dict(enabled_channels)
        # Threads admitted this wake (a forum's posts, a channel's threads):
        # thread id -> label.
        posts: dict[str, str] = {}
        # The channels whose threads the agent acts in: every enabled row.
        parents = fetched_channels

        async def admit_posts(channel_ids) -> None:
            for channel_id in dict.fromkeys(channel_ids):
                if channel_id in enabled_channels or channel_id in forums:
                    continue
                admitted = await self._thread_of_enabled(
                    channel_id,
                    forums,
                    parents,
                    retry_transient=(
                        scheduled is not None and channel_id == scheduled.channel_id
                    ),
                )
                if admitted is None:
                    continue
                forum_id, label = admitted
                enabled_channels[channel_id] = label
                posts[channel_id] = label
                instruction_stores[channel_id] = instruction_stores[forum_id]

        await admit_posts(
            [item.envelope.channel_id for item in batch.waking]
            + [envelope.channel_id for envelope in notifications]
            + ([scheduled.channel_id] if scheduled else [])
        )
        if not enabled_channels or (
            scheduled and scheduled.channel_id not in enabled_channels
        ):
            # A temporarily disabled channel skips this run. The series
            # still belongs to the guild and can resume when re-enabled.
            return ActivationResult(
                responses=[],
                input_tokens=0,
                output_tokens=0,
                cache_read_tokens=0,
                model_id=self.engine.agent_model_id,
                details={"agent": {"note": "no enabled channels"}},
            )

        await self._load_history()
        await self._recheck_unledgered_history()
        await self._withhold_unshown_channel_names(fetched_channels)
        self._scrub_runner_history()
        writer = self.history_writer
        if writer is not None and writer.take_refused_as_too_large(self.guild_id):
            self.engine.agent_runner.must_compact = True
        checked_notifications = await self._checked_notifications(
            notifications, fetched_channels
        )
        if (
            not self.memory_refreshed_at
            or time.monotonic() - self.memory_refreshed_at >= MEMORY_REFRESH_SECONDS
        ):
            self.memory_block = render_memory_block(
                await self.api.get_memory(self.guild_id),
                self.blocked_users,
                identity=self.render_identity,
            )
            self.memory_refreshed_at = time.monotonic()
        opened = opened_recipes(self.engine.agent_runner.history)
        if (
            opened
            or not self.recipes_refreshed_at
            or time.monotonic() - self.recipes_refreshed_at >= RECIPE_REFRESH_SECONDS
        ):
            listed = await self._refresh_recipes()
        else:
            listed = False
        # The notices start the brief, the only place their markers are read
        # back; a list that failed to refresh is no evidence of a change.
        notices = recipe_notices(opened, self.recipe_listing) if listed else ""
        # The head of the brief goes whole to a history without one, and as
        # changes otherwise (#278); the recipe notices start both, where
        # they are read back, and the memory ends them.
        told_so_far = told(self.engine.agent_runner.history)
        current = Channels(
            row_channels,
            forums,
            dict(posts),
            instruction_stores,
            await self._posts_switched_off(
                told_so_far.posts.keys() - posts, forums, parents
            ),
        )

        def scrub(text: str) -> str:
            return scrub_blocked_ids(text, self.blocked_users)

        def preamble(*blocks: str) -> str:
            return "\n\n".join(scrub(block) for block in (notices, *blocks) if block)

        whole_preamble = preamble(current.whole(), self.recipe_block, self.memory_block)
        changes_preamble = preamble(
            current.changes(told_so_far, scrub),
            recipe_changes(self.recipe_listing, told_so_far, scrub),
            memory_changes(self.memory_block, told_so_far),
        )

        # Channels named in the enabled recipes the agent has read, at the
        # revision still listed; a recipe opened this wake adds its own.
        recipe_channels = await self._postable(
            recipe_channel_ids(self.engine.agent_runner.history, self.recipe_listing)
        )

        async def open_recipe(name: str) -> str:
            recipe = await self.api.open_recipe(self.guild_id, name)
            if recipe is None:
                return (
                    f'No recipe named "{name}" is available. Only this server\'s '
                    "enabled recipes can be opened; the RECIPES list in your brief "
                    "names them."
                )
            recipe_channels.update(
                await self._postable(
                    channel_ids_in(str(recipe.get("instructions") or ""))
                )
            )
            # An admin's recipe can name a member who has since opted out;
            # like the memory block, it reaches the model without their id.
            return scrub_blocked_ids(format_opened_recipe(recipe), self.blocked_users)

        async def channel_details(channel_id: str) -> str:
            return await self._channel_details(
                str(channel_id).strip(),
                enabled_channels,
                forums,
                fetched_channels,
                recipe_channels,
            )

        # Posts locked this wake, closed once its messages are sent.
        closing: dict[str, str] = {}

        async def close_post(channel_id: str, reason: str) -> tuple[bool, str]:
            if self.thread_parents.get(channel_id) not in forums:
                return False, (
                    f"Channel {channel_id} is not a post in a forum you are "
                    "enabled in; only those can be closed."
                )
            reason = " ".join(str(reason).split())
            try:
                await self.discord.edit_channel(
                    channel_id, {"locked": True}, reason=reason
                )
            except DiscordRESTError as error:
                if error.status_code == 403:
                    return False, (
                        f"Discord refused to lock post {channel_id}: the bot lacks "
                        "permission there (it needs Manage Threads). The post is "
                        "unchanged; tell a moderator instead."
                    )
                return False, (
                    f"Discord refused to lock post {channel_id} ({error}). The post "
                    "is unchanged."
                )
            closing[channel_id] = reason
            return True, (
                "Post locked: only moderators can post in it now. It closes once "
                "this wake's messages are sent, so explain why in the post now if "
                "you have not."
            )

        async def channel_envs(channel_id: str) -> ChannelEnvironment:
            messages = await self.discord.channel_history(
                channel_id,
                guild_id=self.guild_id,
                limit=HISTORY_FETCH_LIMIT,
            )
            return ChannelEnvironment(visible=messages, bot_user_id=self.bot_user_id)

        async def request_mode(channel_id: str, mode: str, minutes: int) -> str:
            command = ControlCommand(
                command_id=uuid4(),
                guild_id=self.guild_id,
                channel_id=channel_id,
                mode=mode,
                minutes=max(0, minutes),
                created_at=datetime.now(UTC),
                trace_id=batch.trace_id,
            )
            await self.redis.xadd(
                control_stream_key(), {"payload": command.model_dump_json()}
            )
            if mode == "active":
                return f"Monitoring mode set to active for {minutes} minutes."
            return "Monitoring mode set to passive."

        async def drain_notifications() -> str | LedgeredText:
            if scheduled:
                # No consumer-group batch to attach them to. Message wakes
                # must keep their own entries and acknowledgement.
                return "New notifications will arrive in a separate wake."
            arrived, dropped = await self.queue.drain_midrun(batch)
            checked = await self._checked_notifications(
                self._without_blocked(arrived), fetched_channels
            )
            if not checked:
                return "No new notifications."
            # The tools and dispatch read this same dict, so a post that
            # arrived mid-wake can be answered in this wake.
            await admit_posts(
                [notification.envelope.channel_id for notification in checked]
            )
            return render_checked_notifications(checked, dropped)

        async def admit_channel(channel_id: str) -> None:
            await admit_posts([str(channel_id)])

        def channel_list() -> str:
            lines = Channels(row_channels, forums, posts, instruction_stores).lines()
            return scrub_blocked_ids(
                "\n".join(
                    ["Your channels (channel_id at the end of each line):", *lines]
                ),
                self.blocked_users,
            )

        # Fixed for the wake: messages drained mid-run did not start it.
        show_status = batch.started_by_message

        def deps_factory(**kwargs):
            return ProactiveDeps(
                guild_id=self.guild_id,
                discord=self.discord,
                sender=self.sender,
                api=self.api,
                summarize_web=self.summarize_web,
                describe_media=self.media_reader,
                review_image_prompt=self.image_capabilities.review,
                generate_image_bytes=self.image_capabilities.generate,
                author_handler=self.author_handler,
                blocked_users=self.blocked_users,
                show_status=show_status,
                request_mode=request_mode,
                drain_notifications=drain_notifications,
                open_recipe=open_recipe,
                channel_details=channel_details,
                recipe_channels=recipe_channels,
                close_post=close_post,
                admit_channel=admit_channel,
                channel_list=channel_list,
                **kwargs,
            )

        # A block-list refresh may have raced the application claim.
        if scheduled and names_blocked_user(scheduled.note, self.blocked_users):
            if scheduled.run_id:
                await self.api.cancel_scheduled_wake(self.guild_id, scheduled.id)
            return ActivationResult(
                responses=[],
                input_tokens=0,
                output_tokens=0,
                cache_read_tokens=0,
                model_id=self.engine.agent_model_id,
                details={"agent": {"note": "scheduled reminder withheld"}},
            )

        self.engine.deps_factory = deps_factory
        self.engine.agent_runner.on_compacted = self._save_compacted
        try:
            result = await self.engine.wake(
                notifications=tuple(checked_notifications),
                dropped=batch.dropped,
                enabled_channels=enabled_channels,
                instruction_stores=instruction_stores,
                channel_envs=channel_envs,
                brief_preamble=changes_preamble,
                full_brief_preamble=whole_preamble,
                scheduled_brief=wake_brief(scheduled, datetime.now(UTC))
                if scheduled
                else "",
            )
        except BaseException:
            await self._record_failed_usage(batch)
            raise
        try:
            responses = await self._dispatch(
                batch, result, enabled_channels, closing, recipe_channels
            )
            await self._persist_instructions(instruction_stores, persisted_addenda)
            serialized_history = json.loads(
                ModelMessagesTypeAdapter.dump_json(self.engine.agent_runner.history)
            )
            snapshot = await self._save_history(serialized_history)
        except BaseException:
            # The model ran and was billed; the retry runs it again.
            await self._record_usage_best_effort(batch, result)
            raise
        self.history_revision = snapshot.revision
        await self._record_usage(batch, result, responses)
        return result

    async def _refresh_recipes(self) -> bool:
        """Fetch the recipe list; on failure keep the last one and carry on.

        Recipes are an aid, never a reason to drop a wake. A 404 is an
        application from before recipes: no recipes. Returns whether the
        list was fetched.
        """
        try:
            listing = await self.api.list_recipes(self.guild_id)
        except Exception as error:  # noqa: BLE001 — the wake goes on without
            logger.warning(
                "proactive recipe list failed guild=%s: %s",
                self.guild_id,
                type(error).__name__,
            )
            return False
        self.recipe_listing = listing if listing is not None else {"recipes": []}
        self.recipe_block = render_recipe_block(self.recipe_listing)
        self.recipes_refreshed_at = time.monotonic()
        return True

    async def report_failure(self, batch: WakeBatch, error_type: str) -> str | None:
        """Say in Discord that a wake was dropped, at most once per window.

        Returns the channel posted in, or None when there was nowhere to
        post or the window is still held by an earlier failure.
        """
        channel_id = await self._failure_notice_channel(batch)
        if channel_id is None:
            return None
        # Claim last: an unclaimable window must not be spent on a notice
        # that was never going to be sent.
        if not await self.queue.claim_failure_notice(
            self.guild_id, ttl_seconds=FAILURE_NOTICE_INTERVAL_SECONDS
        ):
            return None
        await self.posts.send_message(
            channel_id, failure_notice_text(error_type), feature="failure notice"
        )
        return channel_id

    async def _failure_notice_channel(self, batch: WakeBatch) -> str | None:
        """The channel the wake was for, else any the agent is enabled in.

        Never a forum itself, which takes no messages, nor a channel whose
        type Discord would not tell: one of the threads of an enabled forum
        or channel the wake was for, else another enabled channel, else no
        notice.
        """
        rows = await self.api.list_enabled_channels(self.guild_id)
        if not rows:
            return None
        forums: dict[str, dict] = {}
        plain: list[str] = []
        parents: dict[str, dict] = {}
        for row in rows:
            try:
                channel = await self.discord.channel(row.channel_id)
            except Exception:  # noqa: BLE001 — unknown type: never a destination
                continue
            if row.is_forum or channel.get("type") in FORUM_CHANNEL_TYPES:
                forums[row.channel_id] = channel
                parents[row.channel_id] = channel
            else:
                plain.append(row.channel_id)
                parents[row.channel_id] = channel
        candidates = [item.envelope.channel_id for item in batch.waking]
        candidates += [envelope.channel_id for envelope in batch.notifications]
        candidates = list(dict.fromkeys(candidates))
        for channel_id in candidates:
            if channel_id in plain:
                return channel_id
            if channel_id in forums:
                continue
            if (
                parents
                and await self._thread_of_enabled(channel_id, forums, parents)
                is not None
            ):
                return channel_id
        return plain[0] if plain else None

    async def _save_compacted(self, history: list[ModelMessage]) -> None:
        """Store the wake's compaction (note + kept tail) before its turn
        runs, flagged fresh; the end-of-wake save clears the flag."""
        snapshot = await self._save_history(
            json.loads(ModelMessagesTypeAdapter.dump_json(history)),
            freshly_compacted=True,
        )
        self.history_revision = snapshot.revision

    async def _save_history(
        self, history: list[dict], *, freshly_compacted: bool = False
    ):
        try:
            return await self.history_writer.save(
                guild_id=self.guild_id,
                history=history,
                previous_revision=self.history_revision,
                freshly_compacted=freshly_compacted,
                wake_shaped=True,
            )
        except StaleHistoryError:
            # Someone else (another replica, or a purge) stored a newer
            # revision; this copy is stale and must be reloaded, not kept.
            self.forget_history()
            raise

    def _without_blocked(self, notifications) -> list[NotificationEnvelope]:
        """Drop notifications whose body names a blocked user's id.

        The producer stops emitting them; this is the backstop for anything
        queued before the user was blocked. A recovery is kept: its messages
        are rebuilt one at a time (notification_privacy), so only the blocked
        member's go.
        """
        if self.blocked_users is None:
            return list(notifications)
        kept = []
        for notification in notifications:
            if notification.kind in REBUILT_PER_MESSAGE_KINDS:
                kept.append(notification)
                continue
            ids = SNOWFLAKE_PATTERN.findall(notification.body)
            if any(self.blocked_users.is_blocked(user_id) for user_id in ids):
                continue
            kept.append(notification)
        return kept

    async def _checked_notifications(
        self, notifications, fetched_channels: dict[str, dict]
    ) -> list[CheckedNotification]:
        """The notifications checked with Discord against the list
        (notification_privacy); with no list, read unverified."""
        if self.blocked_users is None:
            return [CheckedNotification.unchecked(item) for item in notifications]
        return await check_notifications(
            notifications,
            discord=self.discord,
            blocked_users=self.blocked_users,
            guild_id=self.guild_id,
            known_channels=fetched_channels,
        )

    async def _recheck_unledgered_history(self) -> None:
        """Rebuild channel reads and briefs saved without a usable ledger
        from what Discord shows now (legacy_recheck), so a selective
        member's mentions and replies in them stay. Runs before the scrub,
        which withholds whatever stays unconfirmed."""
        if self.blocked_users is None or not self.engine.agent_runner.history:
            return
        dumped = json.loads(
            ModelMessagesTypeAdapter.dump_json(self.engine.agent_runner.history)
        )
        rechecked = await recheck_unledgered_reads(
            dumped, self.discord, self.blocked_users, guild_id=self.guild_id
        )
        self._adopt_revised_history(dumped, rechecked)

    async def _withhold_unshown_channel_names(
        self, fetched_channels: dict[str, dict]
    ) -> None:
        """While any member has a rule, replace each saved channel name it
        hides or that was never cleared (channel_labels): a thread's titles
        once its owner limited access, whoever wrote the messages under it.
        Runs after the recheck, whose rebuilt headers name channels by id."""
        if (
            self.blocked_users is None
            or not self.blocked_users.has_restrictions
            or not self.engine.agent_runner.history
        ):
            return
        dumped = json.loads(
            ModelMessagesTypeAdapter.dump_json(self.engine.agent_runner.history)
        )
        withheld = await withhold_unshown_channel_names(
            dumped,
            self.discord,
            self.blocked_users,
            guild_id=self.guild_id,
            cleared=self.cleared_names,
            known_channels=fetched_channels,
        )
        self._adopt_revised_history(dumped, withheld)

    def _scrub_runner_history(self) -> None:
        """Blank opted-out members in the history the model is about to see.

        Run every wake, before the model: a history saved before someone
        opted out (or one kept in memory across wakes) still holds their
        lines. The runner keeps the scrubbed copy; stored bytes are left
        alone, and the next save writes the scrubbed form.
        """
        if self.blocked_users is None or not self.engine.agent_runner.history:
            return
        dumped = json.loads(
            ModelMessagesTypeAdapter.dump_json(self.engine.agent_runner.history)
        )
        self._adopt_revised_history(dumped, scrub_history(dumped, self.blocked_users))

    def _adopt_revised_history(self, dumped: list[dict], revised: list[dict]) -> None:
        """Give the runner the revised history, when it differs from the
        dumped one it was made from."""
        if revised == dumped:
            return
        # A revised text edits a past turn, and Claude thinking signed after
        # it no longer matches its prefix; drop those blocks with it.
        first_edit = next(
            index
            for index, (before, after) in enumerate(zip(dumped, revised, strict=True))
            if before != after
        )
        self.engine.agent_runner.history = strip_claude_thinking(
            list(ModelMessagesTypeAdapter.validate_python(revised)),
            start=first_edit,
        )

    def forget_history(self) -> None:
        """Drop the in-RAM history and memory so the next wake reloads both."""
        self.history_loaded = False
        self.engine.agent_runner.history = []
        self.memory_block = ""
        self.memory_refreshed_at = 0

    async def _sync_with_store(self) -> None:
        """One Redis call per wake, before the model runs.

        - The purge epoch moved: a purge replaced the guild's history, so
          history AND memory are reloaded (saving on the stale in-RAM copy
          would bring the purged user's words back).
        - The history-invalid tombstone exists: the in-RAM copy is dropped
          and the wake refused before the model runs.
        - The stored v1 revision differs from the one this runtime holds:
          another replica ran the guild's last wake, so history is reloaded.
          Without this the wake would run and only then have its save
          refused by the compare-on-revision backstop.
        """
        raw_epoch, raw_revision, raw_invalid = await self.redis.eval(
            _STORE_STATE_LUA,
            3,
            purge_epoch_key(self.guild_id),
            history_key(self.guild_id),
            history_invalid_key(self.guild_id),
        )
        epoch = _decode_or_none(raw_epoch)
        revision = _decode_or_none(raw_revision)
        if _decode_or_none(raw_invalid) == "1":
            # A purge rewrote Postgres but could not replace v1. The Postgres
            # copy is the purged one: under this wake's guild lease, restore
            # v1 from it and carry on. Only when Postgres does not hold the
            # purged revision does the wake defer (no model call, no Discord
            # action) and the guild stay tombstoned.
            self.forget_history()
            self.store_synced = False
            self.history_writer.discard(self.guild_id)
            if not await self.history_repository.recover_tombstone(self.guild_id):
                raise HistoryUnavailableError(
                    f"proactive history tombstoned for guild {self.guild_id}"
                )
            self.purge_epoch = epoch
            self.store_synced = True
            return
        if self.store_synced and epoch != self.purge_epoch:
            # Also when history is not loaded: a cached memory block from
            # before the purge must be refetched too.
            self.forget_history()
        elif self.history_loaded and revision != str(self.history_revision):
            self.history_loaded = False
            self.engine.agent_runner.history = []
        self.purge_epoch = epoch
        self.store_synced = True

    async def _load_history(self) -> None:
        if self.history_loaded:
            return
        snapshot = await self.history_repository.load(self.guild_id)
        self.engine.agent_runner.history = list(
            ModelMessagesTypeAdapter.validate_json(
                json.dumps(snapshot.history).encode()
            )
        )
        self.history_revision = snapshot.revision
        self.history_loaded = True

    async def record_unavailable_retries(
        self, batch: WakeBatch, *, retries: int, recovered: bool
    ) -> None:
        """Put a worker error in the next agent wake's history without waking it."""
        await self._load_history()
        marker = f"[WORKER UNAVAILABLE wake={batch.wake_id}]"
        history = self.engine.agent_runner.history
        if any(
            isinstance(message, ModelRequest)
            and any(
                isinstance(part, UserPromptPart)
                and isinstance(part.content, str)
                and part.content.startswith(marker)
                for part in message.parts
            )
            for message in history
        ):
            return
        outcome = (
            "The same wake eventually completed."
            if recovered
            else "The wake was abandoned and may have missed an action."
        )
        note = (
            f"{marker}\n"
            "This is a worker-generated error record, not a Discord user message "
            "or a request to respond now. A model request returned HTTP 503 "
            f"UNAVAILABLE. The worker retried {retries} time(s) after the "
            f"initial attempt. {outcome} Use this context on the next real wake."
        )
        updated = [
            *history,
            ModelRequest(parts=[UserPromptPart(note)]),
            ModelResponse(parts=[TextPart("Worker error recorded for the next wake.")]),
        ]
        snapshot = await self._save_history(
            json.loads(ModelMessagesTypeAdapter.dump_json(updated))
        )
        self.engine.agent_runner.history = updated
        self.history_revision = snapshot.revision

    async def _dispatch(
        self,
        batch: WakeBatch,
        result: ActivationResult,
        enabled_channels: dict[str, str],
        closing: dict[str, str] | None = None,
        recipe_channels: set[str] = frozenset(),
    ) -> int:
        dispatched = 0
        for response_index, response in enumerate(result.responses):
            if (
                response.channel_id not in enabled_channels
                and response.channel_id not in recipe_channels
            ):
                continue
            sent_any = False
            parts = self._with_channel_mentions(split_for_discord(response.content))
            for part_index, part in enumerate(parts):
                action_id = f"response:{response_index}:part:{part_index}"
                if await self.journal.completed(
                    self.guild_id, batch.wake_id, action_id
                ):
                    sent_any = True
                    continue
                try:
                    sent = await self.posts.send_message(
                        response.channel_id,
                        part,
                        feature="reply",
                        reply_to_id=(response.reply_to_id if part_index == 0 else None),
                    )
                except QubitSendRefused:
                    # The rest of a reply makes no sense without this part.
                    await self._record_refused(
                        batch,
                        *(
                            f"response:{response_index}:part:{later}"
                            for later in range(part_index, len(parts))
                        ),
                    )
                    break
                await self.journal.record(
                    self.guild_id,
                    batch.wake_id,
                    action_id,
                    str(sent.get("id", "sent")),
                )
                sent_any = True
            if sent_any:
                dispatched += 1
        for index, reaction in enumerate(result.reactions):
            if reaction.channel_id not in enabled_channels:
                continue
            action_id = f"reaction:{index}"
            if await self.journal.completed(self.guild_id, batch.wake_id, action_id):
                continue
            try:
                await self.posts.add_reaction(
                    reaction.channel_id,
                    reaction.message_id,
                    reaction.emoji,
                    feature="reaction",
                )
            except QubitSendRefused:
                await self._record_refused(batch, action_id)
                continue
            await self.journal.record(
                self.guild_id, batch.wake_id, action_id, "reacted"
            )
        deps = self.engine.last_deps
        if isinstance(deps, ProactiveDeps):
            images_by_channel: dict[str, list] = {}
            for pending in deps.pending_images:
                if pending.channel_id in enabled_channels:
                    images_by_channel.setdefault(pending.channel_id, []).append(pending)
            for channel_id, pending_images in images_by_channel.items():
                action_id = f"images:{channel_id}"
                if await self.journal.completed(
                    self.guild_id, batch.wake_id, action_id
                ):
                    continue
                reply_to_id = next(
                    (
                        response.reply_to_id
                        for response in result.responses
                        if response.channel_id == channel_id and response.reply_to_id
                    ),
                    None,
                )
                try:
                    sent = await self.posts.send_files(
                        channel_id,
                        [
                            (image.filename, image.data, image.mime_type)
                            for image in pending_images
                        ],
                        feature="image",
                        reply_to_id=reply_to_id,
                    )
                except QubitSendRefused:
                    await self._record_refused(batch, action_id)
                    continue
                await self.journal.record(
                    self.guild_id,
                    batch.wake_id,
                    action_id,
                    str(sent.get("id", "sent")),
                )
        # Last, after every message: a post locked this wake is closed, so
        # its explanation is already in it. The lock already holds; a close
        # that fails is logged, not retried with the wake.
        for channel_id, reason in (closing or {}).items():
            action_id = f"close:{channel_id}"
            if await self.journal.completed(self.guild_id, batch.wake_id, action_id):
                continue
            try:
                await self.discord.edit_channel(
                    channel_id, {"archived": True, "locked": True}, reason=reason
                )
            except DiscordRESTError as error:
                logger.warning(
                    "proactive post close failed guild=%s channel=%s: %s",
                    self.guild_id,
                    channel_id,
                    error,
                )
                continue
            await self.journal.record(self.guild_id, batch.wake_id, action_id, "closed")
        return dispatched

    async def _record_refused(self, batch: WakeBatch, *action_ids: str) -> None:
        """Mark sends Qubit was refused (the sender logged why) as done with, so
        a retry of the wake for another reason does not try them again."""
        for action_id in action_ids:
            await self.journal.record(
                self.guild_id, batch.wake_id, action_id, "refused"
            )

    def _with_channel_mentions(self, parts: list[str]) -> list[str]:
        """The parts of a reply with "#name" of a channel made a mention.

        Uses the channel names already read and asks Discord nothing. On any
        failure the parts are posted as written.
        """
        try:
            if not any(names_a_channel(part) for part in parts):
                return parts
            self._read_channel_names_when_due()
            if not self.channel_names:
                return parts
            linked = link_parts(parts, self.channel_names)
            if len(linked) != len(parts):
                return parts
            return linked
        except Exception:  # noqa: BLE001 - the reply is posted either way
            logger.warning(
                "channel mentions failed for guild %s; posting as written",
                self.guild_id,
                exc_info=True,
            )
            return parts

    def _read_channel_names_when_due(self) -> None:
        """Start reading the guild's channel names in the background if it is
        time to. Never raises and never waits."""
        try:
            now = time.monotonic()
            if now < self.channel_names_due_at:
                return
            if self.channel_names_read is not None and not (
                self.channel_names_read.done()
            ):
                return
            self.channel_names_due_at = now + CHANNEL_NAMES_RETRY_SECONDS
            self.channel_names_read = asyncio.get_running_loop().create_task(
                self._read_channel_names()
            )
        except Exception:  # noqa: BLE001 - mentions are a nicety
            logger.warning(
                "channel names read could not start for guild %s",
                self.guild_id,
                exc_info=True,
            )

    async def _read_channel_names(self) -> None:
        try:
            records = await asyncio.wait_for(
                self.discord.guild_channels(self.guild_id),
                CHANNEL_NAMES_TIMEOUT_SECONDS,
            )
            self.channel_names = channel_names(records)
            self.channel_names_due_at = time.monotonic() + CHANNEL_NAMES_REFRESH_SECONDS
        except Exception as error:  # noqa: BLE001 - the last list stays in use
            # The type only: a Discord error can carry the request's path.
            logger.warning(
                "channel names of guild %s could not be read (%s); keeping the "
                "last list",
                self.guild_id,
                type(error).__name__,
            )

    async def _persist_instructions(
        self,
        instruction_stores: dict[str, InstructionStore],
        persisted_addenda: dict[str, str],
    ) -> None:
        # Enabled rows only: a thread shares its parent's store, which is
        # saved on the parent.
        for channel_id, persisted in persisted_addenda.items():
            stored = instruction_stores[channel_id].to_stored()
            if stored == persisted:
                continue
            await self.api.set_watch_addendum(
                guild_id=self.guild_id,
                channel_id=channel_id,
                enabled=True,
                watch_addendum=stored,
            )

    async def _thread_parent(
        self, channel_id: str, *, retry_transient: bool = False
    ) -> tuple[str | None, dict | None]:
        """The channel this one is a thread of, and the thread; (None, None)
        when it is not a thread or Discord would not say. A scheduled target
        propagates transient failures to the worker for a later attempt."""
        if channel_id in self.thread_parents:
            self.thread_parents.move_to_end(channel_id)
            if self.thread_parents[channel_id] is None:
                return None, None
        try:
            post = await self.discord.channel(channel_id)
        except DiscordRESTError as error:
            # Skipping the scheduled target would acknowledge the run. Let
            # the worker fail this attempt instead, before calling the model.
            status = error.status_code
            if retry_transient and (
                status is None or status in (408, 429) or 500 <= status < 600
            ):
                raise
            # Gone for good; a refusal (403) can be undone by a permission
            # change, so it is asked again next time.
            if status == 404:
                self._remember_thread_parent(channel_id, None)
            return None, None
        await self.cleared_names.record([post])
        if channel_id not in self.thread_parents:
            parent_id = post.get("parent_id")
            self._remember_thread_parent(
                channel_id,
                str(parent_id)
                if post.get("type") in THREAD_CHANNEL_TYPES and parent_id
                else None,
            )
        return self.thread_parents[channel_id], post

    async def _channel_details(
        self,
        channel_id: str,
        enabled_channels: dict[str, str],
        forums: dict[str, dict],
        fetched: dict[str, dict],
        recipe_channels: set[str],
    ) -> str:
        """channel_details for one id: an enabled channel or forum, a channel
        an enabled recipe names, or a thread or post under an enabled one
        that is not switched off on its own, with its parent. Anything else
        is refused, so the bot's token reads no channel the agent does not
        know about."""
        refusal = (
            f"Channel {channel_id} is not one you can read: only the channels "
            "you are enabled in, their public threads and posts, their "
            f"parents, and channels your recipes name. {RECIPE_CHANNEL_HINT}"
        )
        enabled = (
            channel_id in enabled_channels
            or channel_id in forums
            or channel_id in recipe_channels
        )
        try:
            channel = fetched.get(channel_id) or forums.get(channel_id)
            if channel is None:
                channel = await self.discord.channel(channel_id)
        except DiscordRESTError:
            return refusal
        parent_id = str(channel.get("parent_id") or "")
        is_thread = channel.get("type") in THREAD_CHANNEL_TYPES and parent_id
        if not enabled:
            # A private thread under a watched channel is not the agent's to
            # see; the bot sees them only through Manage Threads.
            if (
                not is_thread
                or channel.get("type") == PRIVATE_THREAD_TYPE
                or not (parent_id in enabled_channels or parent_id in forums)
            ):
                return refusal
            own = await self.api.get_channel_settings(self.guild_id, channel_id)
            if own is not None and not own.get("enabled"):
                return refusal
        parent = None
        if is_thread:
            parent = fetched.get(parent_id) or forums.get(parent_id)
            if parent is None:
                try:
                    parent = await self.discord.channel(parent_id)
                except DiscordRESTError:
                    parent = None
        await self.cleared_names.record([channel])
        return channel_details_text(channel, parent, self.blocked_users)

    async def _postable(self, channel_ids) -> set[str]:
        """The ids among these that are text channels of this guild. A
        recipe can name anything (a member, a role, another server's
        channel); only this server's text channels can be posted to."""
        postable: set[str] = set()
        for channel_id in channel_ids:
            if channel_id not in self.recipe_channel_checks:
                try:
                    channel = await self.discord.channel(channel_id)
                except DiscordRESTError as error:
                    if error.status_code != 404:
                        continue
                    channel = {}
                self.recipe_channel_checks[channel_id] = (
                    str(channel.get("guild_id")) == self.guild_id
                    and channel.get("type") in POSTABLE_CHANNEL_TYPES
                )
                while (
                    len(self.recipe_channel_checks) > RECIPE_CHANNEL_CACHE_MAX_ENTRIES
                ):
                    self.recipe_channel_checks.popitem(last=False)
            if self.recipe_channel_checks[channel_id]:
                postable.add(channel_id)
        return postable

    def _remember_thread_parent(self, channel_id: str, parent_id: str | None) -> None:
        self.thread_parents[channel_id] = parent_id
        while len(self.thread_parents) > FORUM_PARENT_CACHE_MAX_ENTRIES:
            self.thread_parents.popitem(last=False)

    async def _thread_of_enabled(
        self,
        channel_id: str,
        forums: dict[str, dict],
        parents: dict[str, dict],
        *,
        retry_transient: bool = False,
    ) -> tuple[str, str] | None:
        """(parent id, label) when the channel is a post of an enabled forum
        or a thread of an enabled text or announcement channel (``parents``:
        the enabled rows by id, forums included) and has no settings row of
        its own saying off."""
        parent_id, post = await self._thread_parent(
            channel_id, retry_transient=retry_transient
        )
        if parent_id not in parents:
            return None
        own = await self.api.get_channel_settings(self.guild_id, channel_id)
        if own is not None and not own.get("enabled"):
            return None  # /proactive off in the thread: just this one is off
        if parent_id in forums:
            label = forum_post_label(post, forums[parent_id], self.blocked_users)
        else:
            label = thread_label(post, parents[parent_id], self.blocked_users)
        return parent_id, label

    async def _posts_switched_off(
        self,
        post_ids: Iterable[str],
        forums: dict[str, dict],
        parents: dict[str, dict] | None = None,
    ) -> set[str]:
        """Those of these threads, told to the agent and not admitted this
        wake, that are switched off on their own while their parent is on. A
        thread whose parent is off goes with the parent's own notice."""
        parents = forums if parents is None else parents
        switched_off: set[str] = set()
        for post_id in sorted(post_ids):
            if post_id in self.thread_parents:
                self.thread_parents.move_to_end(post_id)
                parent_id = self.thread_parents[post_id]
            else:
                parent_id, _post = await self._thread_parent(post_id)
            if parent_id not in parents:
                continue
            own = await self.api.get_channel_settings(self.guild_id, post_id)
            if own is not None and not own.get("enabled"):
                switched_off.add(post_id)
        return switched_off

    async def _record_usage(
        self,
        batch: WakeBatch,
        result: ActivationResult,
        responses: int,
        outcome: str = "completed",
    ) -> None:
        entries = _usage_entries(result.usage_by_model)
        if entries:
            await self.api.record_usage(
                guild_id=self.guild_id,
                wake_id=_attempt_id(batch),
                metered_at=datetime.now(UTC),
                passive=batch.passive,
                responses=responses,
                entries=entries,
                wake=_wake_report(batch, result, outcome),
            )

    async def _record_usage_best_effort(
        self, batch: WakeBatch, result: ActivationResult
    ) -> None:
        try:
            await self._record_usage(batch, result, 0, outcome="failed")
        except Exception as error:  # noqa: BLE001 — the wake's error goes on
            logger.error(
                "proactive wake usage report failed guild=%s wake=%s\n%s",
                self.guild_id,
                batch.wake_id,
                exception_trace(error),
            )

    async def _record_failed_usage(self, batch: WakeBatch) -> None:
        """Report what a wake that raised was billed for, then clear it.

        Best effort: the wake's own error is what the worker acts on.
        """
        unreported = getattr(self.engine.agent_runner, "unreported_usage", None)
        entries = _usage_entries(unreported)
        if unreported:
            unreported.clear()
        if not entries:
            return
        try:
            await self.api.record_usage(
                guild_id=self.guild_id,
                wake_id=_attempt_id(batch),
                metered_at=datetime.now(UTC),
                passive=batch.passive,
                responses=0,
                entries=entries,
                wake=_wake_report(batch, None, "failed"),
            )
        except Exception as error:  # noqa: BLE001
            logger.error(
                "proactive failed-wake usage report failed guild=%s wake=%s\n%s",
                self.guild_id,
                batch.wake_id,
                exception_trace(error),
            )

    def _local_notification(
        self,
        batch: WakeBatch,
        *,
        kind: str,
        channel_id: str,
        channel_name: str,
        body: str,
    ) -> NotificationEnvelope:
        return NotificationEnvelope(
            schema_version=1,
            notification_id=uuid4(),
            guild_id=self.guild_id,
            channel_id=channel_id,
            channel_name=channel_name,
            kind=kind,
            created_at=datetime.now(UTC),
            body=body,
            message_ids=(),
            wakes=False,
            passive=batch.waking[0].envelope.passive if batch.waking else False,
            watcher_usage={},
            trace_id=batch.trace_id,
        )


class GuildRuntimeRegistry:
    """Caches one independently stateful runtime for each guild."""

    def __init__(self, factory):
        self._factory = factory
        self._runtimes: dict[str, GuildRuntime] = {}

    async def get(self, guild_id: str) -> GuildRuntime:
        runtime = self._runtimes.get(guild_id)
        if runtime is None:
            runtime = await self._factory(guild_id)
            self._runtimes[guild_id] = runtime
        return runtime

    def forget(self, guild_id: str) -> None:
        """Make a cached runtime reload its history and memory next wake."""
        runtime = self._runtimes.get(guild_id)
        if runtime is not None:
            runtime.forget_history()

    @property
    def guild_ids(self) -> frozenset[str]:
        return frozenset(self._runtimes)
