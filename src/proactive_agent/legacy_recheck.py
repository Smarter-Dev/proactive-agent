"""Channel reads and wake briefs saved without a usable ledger, rebuilt
from what Discord shows now.

Older workers and the embedded bot saved what the model read as plain text
(saved_text describes both formats). Such text says which messages it came
from but not whether each was addressed to the bot, and it is the text as it
was then: a message edited since may say something else, and a line inside
a message's text can look like the start of another message. So the saved
text is never taken as proof of anything.

While selective rules apply, a channel read (``channel_history``,
``lookup_message``) or a brief (a wake brief, a ``read_notifications``
return) that names a selective member is rebuilt: each message it names is
fetched from Discord, and what is shown is that message as Discord shows it
now, by the author Discord names, with a ledger written from Discord's facts
(optout_gate then withholds whatever the list hides). A message Discord no
longer has, will not show, or shows by another author becomes a withheld
line. Saved text no message accounts for is recorded unverified, so it stays
withheld under any rule. Lookups are bounded per wake; a text that needs
more than are left, or whose lookups fail, is left as it was, and the
fallback in optout_gate withholds it.

A ledger that does not cover its text's lines is treated as missing.
"""

from __future__ import annotations

import json
import logging

from proactive_agent.discord import MESSAGE_UNAVAILABLE_STATUSES, DiscordRESTError
from proactive_agent.environment import ChannelEnvironment
from proactive_agent.message_privacy import (
    LedgeredText,
    ledger_from_metadata,
    ledger_matches,
    ledger_part_index,
)
from proactive_agent.optout_gate import LEGACY_NOTIFICATION_WITHHELD
from proactive_agent.saved_text import (
    ADDRESSED_KINDS,
    TRANSCRIPT_LINE_START,
    SavedMessage,
    SavedNotification,
    saved_messages,
    saved_notifications,
)
from proactive_agent.transcript import BLOCKED_LINE
from proactive_agent.types import BlockedMessage, ChannelMessage

logger = logging.getLogger(__name__)

MAX_LEGACY_LOOKUPS_PER_WAKE = 50
RECHECKED_TOOLS = frozenset({"channel_history", "lookup_message"})
NOTIFICATION_READS = frozenset({"read_notifications"})


async def recheck_unledgered_reads(
    history: list[dict],
    discord,
    blocked_users,
    *,
    guild_id: str,
    max_lookups: int = MAX_LEGACY_LOOKUPS_PER_WAKE,
) -> list[dict]:
    """A copy of the serialized history in which each unledgered channel
    read, wake brief and notifications read that Discord could account for
    is rebuilt, with its ledger. The input is not mutated.
    """
    if blocked_users is None or not blocked_users.has_selective_rules:
        return history
    rebuilder = _Rebuilder(discord, blocked_users, guild_id, max_lookups)
    channel_of_call = _channels_of_tool_calls(history)
    rechecked: list[dict] = []
    for message in history:
        parts = message.get("parts")
        if not isinstance(parts, list):
            rechecked.append(message)
            continue
        request_metadata = message.get("metadata")
        brief_described = _described_part(request_metadata, parts) is not None
        new_parts = []
        for index, part in enumerate(parts):
            if not brief_described and _unledgered_brief(part):
                ledger = await rebuilder.notifications(part["content"])
                if ledger is not None:
                    request_metadata = {
                        **(request_metadata or {}),
                        **ledger.request_metadata(index),
                    }
                    brief_described = True
                    part = {**part, "content": ledger.text}
                new_parts.append(part)
                continue
            if _unledgered_tool_return(part, NOTIFICATION_READS):
                ledger = await rebuilder.notifications(part["content"])
                new_parts.append(_with_ledger(part, ledger))
                continue
            channel_id = channel_of_call.get(_tool_call_id(part))
            if channel_id is None or not _unledgered_tool_return(part, RECHECKED_TOOLS):
                new_parts.append(part)
                continue
            ledger = await rebuilder.transcript(channel_id, part["content"])
            new_parts.append(_with_ledger(part, ledger))
        rebuilt = {**message, "parts": new_parts}
        if request_metadata is not message.get("metadata"):
            rebuilt["metadata"] = request_metadata
        rechecked.append(rebuilt)
    return rechecked


class _Rebuilder:
    """Rebuilds saved texts from Discord within one wake's lookup budget."""

    def __init__(self, discord, blocked_users, guild_id: str, max_lookups: int):
        self._discord = discord
        self._selective = blocked_users.selective_user_ids
        self._guild_id = guild_id
        self._channel_ids_by_name: dict[str, list[str]] | None = None
        self._lookups_left = max_lookups

    async def transcript(self, channel_id: str, text: str) -> LedgeredText | None:
        """The saved transcript rebuilt from Discord; None when it names no
        selective member, needs more lookups than are left, or Discord
        could not be asked."""
        groups = saved_messages(text)
        if not any(group.author_id in self._selective for group in groups):
            return None
        claimed_ids = list(
            dict.fromkeys(group.message_id for group in groups if group.author_id)
        )
        if len(claimed_ids) > self._lookups_left:
            return None
        current: dict[str, ChannelMessage | BlockedMessage | None] = {}
        try:
            for message_id in claimed_ids:
                current[message_id] = await self._fetch(channel_id, message_id)
        except DiscordRESTError as error:
            logger.warning(
                "legacy history recheck stopped status=%s", error.status_code
            )
            return None
        environment = ChannelEnvironment(
            visible=[
                message
                for message in current.values()
                if isinstance(message, ChannelMessage)
            ],
            bot_user_id=self._discord.bot_user_id or "",
        )
        return LedgeredText.joined(_rebuilt_lines(groups, current, environment))

    async def notifications(self, text: str) -> LedgeredText | None:
        """The saved brief rebuilt from Discord; None when no mention or
        reply in it comes from a selective member, when it needs more
        lookups than are left, or when Discord could not be asked.

        Lines before the first notification are the brief's own and kept.
        From the first notification on, a mention or reply is replaced by
        its message as Discord shows it now; anything else (a summary, a
        recovery, a reaction, the watch instructions) could be or hold
        another message's text and is recorded unverified.
        """
        notifications = saved_notifications(text)
        addressed = [item for item in notifications if item.kind in ADDRESSED_KINDS]
        if not any(item.author_id in self._selective for item in addressed):
            return None
        askable = [item for item in addressed if _askable(item)]
        if len(askable) + self._listing_cost(askable) > self._lookups_left:
            return None
        pieces: list[LedgeredText] = []
        past_first_notification = False
        try:
            for notification in notifications:
                past_first_notification |= notification.kind is not None
                if not past_first_notification:
                    pieces.append(LedgeredText.plain(notification.text))
                elif _askable(notification):
                    pieces.append(await self._rebuilt_notification(notification))
                else:
                    pieces.append(LedgeredText.unverified(notification.text))
        except DiscordRESTError as error:
            logger.warning("legacy brief recheck stopped status=%s", error.status_code)
            return None
        return LedgeredText.joined(pieces)

    async def _rebuilt_notification(
        self, notification: SavedNotification
    ) -> LedgeredText:
        """The notification's message as Discord shows it now, under a
        header naming the channel and message; the withheld notice when
        Discord does not show that message by the author the notification
        names."""
        channel = await self._resolved_channel(notification)
        if channel is None:
            return LedgeredText.plain(LEGACY_NOTIFICATION_WITHHELD)
        channel_id, channel_label = channel
        message = await self._fetch(channel_id, notification.message_id)
        if not _by_author(message, notification.author_id):
            return LedgeredText.plain(LEGACY_NOTIFICATION_WITHHELD)
        rendered = ChannelEnvironment(
            visible=[message], bot_user_id=self._discord.bot_user_id or ""
        ).render_ledgered([message])
        header = (
            f"[#{channel_label}, channel_id={channel_id}] "
            f"[{notification.stamp}, {notification.kind}] "
            f"Message id={message.id}, as Discord shows it now:"
        )
        return LedgeredText.from_parts(
            [(f"{header}\n{rendered.text}", (message.privacy_facts(),))]
        )

    def _listing_cost(self, notifications: list[SavedNotification]) -> int:
        """One lookup when a notification names its channel only by name
        and the guild's channel list has not been read this wake."""
        needs_listing = self._channel_ids_by_name is None and any(
            item.channel_id is None for item in notifications
        )
        return 1 if needs_listing else 0

    async def _resolved_channel(
        self, notification: SavedNotification
    ) -> tuple[str, str] | None:
        """The notification's channel id and the label to show for it; None
        when its name matches no listed channel (a thread) or more than
        one."""
        if notification.channel_id is not None:
            return notification.channel_id, notification.channel_id
        if self._channel_ids_by_name is None:
            self._lookups_left -= 1
            listing = await self._discord.guild_channels(self._guild_id)
            self._channel_ids_by_name = _channel_ids_by_name(listing)
        ids = self._channel_ids_by_name.get(notification.channel, [])
        if len(ids) != 1:
            return None
        return ids[0], notification.channel

    async def _fetch(
        self, channel_id: str, message_id: str
    ) -> ChannelMessage | BlockedMessage | None:
        """The message as Discord shows it now; None when Discord no longer
        has it or will not show it. Raises DiscordRESTError for any other
        failure."""
        self._lookups_left -= 1
        try:
            return await self._discord.fetch_message(channel_id, message_id)
        except DiscordRESTError as error:
            if error.status_code not in MESSAGE_UNAVAILABLE_STATUSES:
                raise
            return None


def _channel_ids_by_name(listing: list[dict]) -> dict[str, list[str]]:
    ids_by_name: dict[str, list[str]] = {}
    for channel in listing:
        name = channel.get("name")
        if isinstance(name, str) and channel.get("id") is not None:
            ids_by_name.setdefault(name, []).append(str(channel["id"]))
    return ids_by_name


def _rebuilt_lines(
    groups: list[SavedMessage],
    current: dict[str, ChannelMessage | BlockedMessage | None],
    environment: ChannelEnvironment,
) -> list[LedgeredText]:
    """Each saved message as Discord shows it now, or BLOCKED_LINE.

    Lines no member line claims are kept plain before the first transcript
    line (a tool's timestamp, ``(no messages)``) and when blank or already
    BLOCKED_LINE. After it they may be part of a message whose author could
    not be read, so they are recorded unverified.
    """
    pieces: list[LedgeredText] = []
    past_first_line = False
    for group in groups:
        if group.author_id is not None:
            past_first_line = True
            message = current[group.message_id]
            if _by_author(message, group.author_id):
                pieces.append(environment.render_ledgered([message]))
            else:
                pieces.append(LedgeredText.plain(BLOCKED_LINE))
            continue
        stripped = group.text.strip()
        past_first_line |= TRANSCRIPT_LINE_START.match(stripped) is not None
        if not past_first_line or stripped in ("", BLOCKED_LINE):
            pieces.append(LedgeredText.plain(group.text))
        else:
            pieces.append(LedgeredText.unverified(group.text))
    return pieces


def _by_author(message: object, author_id: str | None) -> bool:
    return isinstance(message, ChannelMessage) and message.author_id == author_id


def _askable(notification: SavedNotification) -> bool:
    return (
        notification.kind in ADDRESSED_KINDS
        and notification.channel is not None
        and notification.message_id is not None
        and notification.author_id is not None
    )


def _with_ledger(part: dict, ledger: LedgeredText | None) -> dict:
    if ledger is None:
        return part
    return {
        **part,
        "content": ledger.text,
        "metadata": {**(part.get("metadata") or {}), **ledger.metadata()},
    }


def _described_part(metadata: object, parts: list) -> int | None:
    """The index of the brief a request's ledger describes; None when the
    ledger is missing, names no text part, or does not cover its lines."""
    index = ledger_part_index(metadata)
    if index is None or index >= len(parts) or not isinstance(parts[index], dict):
        return None
    content = parts[index].get("content")
    if not isinstance(content, str):
        return None
    if not ledger_matches(content, ledger_from_metadata(metadata)):
        return None
    return index


def _unledgered_brief(part: object) -> bool:
    return (
        isinstance(part, dict)
        and part.get("part_kind") == "user-prompt"
        and isinstance(part.get("content"), str)
    )


def _tool_call_id(part: object) -> str | None:
    if not isinstance(part, dict):
        return None
    return part.get("tool_call_id")


def _unledgered_tool_return(part: object, tool_names: frozenset[str]) -> bool:
    """A saved return of one of these tools whose ledger is missing or does
    not cover its lines."""
    if not (
        isinstance(part, dict)
        and part.get("part_kind") == "tool-return"
        and part.get("tool_name") in tool_names
        and isinstance(part.get("content"), str)
    ):
        return False
    segments = ledger_from_metadata(part.get("metadata"))
    return segments is None or not ledger_matches(part["content"], segments)


def _channels_of_tool_calls(history: list[dict]) -> dict[str, str]:
    """The channel each recheckable tool call named, by tool call id."""
    channels: dict[str, str] = {}
    for message in history:
        for part in message.get("parts") or ():
            if not isinstance(part, dict) or part.get("part_kind") != "tool-call":
                continue
            if part.get("tool_name") not in RECHECKED_TOOLS:
                continue
            args = part.get("args")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            channel_id = args.get("channel_id") if isinstance(args, dict) else None
            if isinstance(channel_id, str) and channel_id.isdigit():
                channels[part.get("tool_call_id")] = channel_id
    return channels
