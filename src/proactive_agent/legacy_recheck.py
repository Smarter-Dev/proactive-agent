"""Channel reads and wake briefs saved without a message ledger, rechecked
with Discord.

A ``channel_history`` or ``lookup_message`` return saved before ledgers
existed shows each line's author and message id, but not whether the message
was addressed to the bot. Without that, a selective member's line is
withheld (``optout_gate.blank_blocked_lines``). While selective rules apply,
this asks Discord for every message of such a return, bounded per wake, and
writes a ledger from what Discord says. Discord's answer decides; a message
it no longer has, or one it will not show, stays withheld. A return that
needs more lookups than are left, or whose lookups fail, is left as it was.

A wake brief (or a ``read_notifications`` return) saved without a ledger is
treated the same way when one of its mention or reply-to-bot notifications
comes from a selective member: Discord is asked about every such
notification of that text, and the ledger records each one as Discord
describes it. A summary, a notification that names no channel and any other
notification that names a restricted member are recorded unverified, so
they stay withheld.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from proactive_agent.agent import MEMBER_LINE_PREFIX
from proactive_agent.discord import MESSAGE_UNAVAILABLE_STATUSES, DiscordRESTError
from proactive_agent.message_privacy import (
    LedgeredText,
    MessageFacts,
    TextSegment,
    ledger_from_metadata,
    ledger_part_index,
)
from proactive_agent.notification_privacy import ADDRESSED_KINDS
from proactive_agent.optout_gate import (
    SNOWFLAKE_PATTERN,
    SUMMARIZING_KINDS,
    notification_blocks,
)
from proactive_agent.transcript import BLOCKED_LINE
from proactive_agent.types import ChannelMessage

logger = logging.getLogger(__name__)

MAX_LEGACY_LOOKUPS_PER_WAKE = 50
RECHECKED_TOOLS = frozenset({"channel_history", "lookup_message"})
NOTIFICATION_READS = frozenset({"read_notifications"})
_LINE_MESSAGE_ID_PREFIX = "[id="
# On a notification's first line, all written by the bot except names: the
# channel id it was sent in, the sender's metadata, then the id of the
# message. A name can imitate the metadata only before the real one, so the
# last match counts.
_HEADER_CHANNEL = re.compile(r"^\[#[^\]\n]*, channel_id=([0-9]{15,22})\] ")
_SENT_MESSAGE = re.compile(r" (?:in|with) message id=([0-9]{15,22}) \(sent_at=")
_SENDER = re.compile(r"\(username [^,\n]*, id ([0-9]{15,22})")
_REACTOR = re.compile(r"\(id ([0-9]{15,22})\) reacted ")
_REACTED_MESSAGE = re.compile(r" to your message ([0-9]{15,22})")


@dataclass(frozen=True)
class SavedNotification:
    """One notification of a saved brief: its kind (None for the brief's
    own text), its lines, and what its first line says it came from."""

    kind: str | None
    lines: tuple[str, ...]
    channel_id: str | None = None
    message_id: str | None = None
    author_id: str | None = None


def saved_notifications(text: str) -> list[SavedNotification]:
    """The text split the way withhold_unchecked_notifications reads it."""
    notifications: list[SavedNotification] = []
    for kind, lines in notification_blocks(text):
        if kind not in ADDRESSED_KINDS:
            notifications.append(SavedNotification(kind, tuple(lines)))
            continue
        header = lines[0]
        channel = _HEADER_CHANNEL.match(header)
        sent = list(_SENT_MESSAGE.finditer(header))
        senders = list(_SENDER.finditer(header, 0, sent[-1].start())) if sent else []
        notifications.append(
            SavedNotification(
                kind,
                tuple(lines),
                channel_id=channel[1] if channel else None,
                message_id=sent[-1][1] if sent else None,
                author_id=senders[-1][1] if senders else None,
            )
        )
    return notifications


@dataclass(frozen=True)
class SavedMessage:
    """One message's lines in a saved transcript; no ids for other text."""

    text: str
    author_id: str | None = None
    message_id: str | None = None


def saved_messages(text: str) -> list[SavedMessage]:
    """The transcript split the way blank_blocked_lines reads it: a member
    line and its continuation lines are one message, other lines stand
    alone."""
    groups: list[SavedMessage] = []
    for line in text.split("\n"):
        stripped = line.lstrip()
        member = MEMBER_LINE_PREFIX.match(stripped)
        if member is not None:
            message_id = stripped[len(_LINE_MESSAGE_ID_PREFIX) : stripped.index("]")]
            groups.append(SavedMessage(line, member[3], message_id))
            continue
        starts_line = stripped.startswith(_LINE_MESSAGE_ID_PREFIX)
        if (
            groups
            and groups[-1].author_id is not None
            and not (starts_line or stripped == BLOCKED_LINE)
        ):
            last = groups[-1]
            groups[-1] = SavedMessage(
                f"{last.text}\n{line}", last.author_id, last.message_id
            )
            continue
        groups.append(SavedMessage(line))
    return groups


async def recheck_unledgered_reads(
    history: list[dict],
    discord,
    blocked_users,
    *,
    max_lookups: int = MAX_LEGACY_LOOKUPS_PER_WAKE,
) -> list[dict]:
    """A copy of the serialized history with a ledger written for each
    unledgered channel read, wake brief and notifications read Discord
    could confirm. The input is not mutated.
    """
    if blocked_users is None or not blocked_users.has_selective_rules:
        return history
    selective = blocked_users.selective_user_ids
    channel_of_call = _channels_of_tool_calls(history)
    lookups_left = max_lookups
    rechecked: list[dict] = []
    for message in history:
        parts = message.get("parts")
        if not isinstance(parts, list):
            rechecked.append(message)
            continue
        request_metadata = message.get("metadata")
        request_ledgered = ledger_part_index(request_metadata) is not None
        new_parts = []
        for index, part in enumerate(parts):
            if not request_ledgered and _unledgered_brief(part):
                ledger, lookups = await _notifications_ledger(
                    part["content"], discord, blocked_users, lookups_left
                )
                lookups_left -= lookups
                if ledger is not None:
                    request_metadata = {
                        **(request_metadata or {}),
                        **ledger.request_metadata(index),
                    }
                    request_ledgered = True
                new_parts.append(part)
                continue
            if _unledgered_tool_return(part, NOTIFICATION_READS):
                ledger, lookups = await _notifications_ledger(
                    part["content"], discord, blocked_users, lookups_left
                )
                lookups_left -= lookups
                new_parts.append(_with_ledger(part, ledger))
                continue
            channel_id = channel_of_call.get(_tool_call_id(part))
            if channel_id is None or not _unledgered_tool_return(part, RECHECKED_TOOLS):
                new_parts.append(part)
                continue
            groups = saved_messages(part["content"])
            members = [group for group in groups if group.author_id is not None]
            if not any(group.author_id in selective for group in members):
                new_parts.append(part)
                continue
            if len(members) > lookups_left:
                new_parts.append(part)
                continue
            lookups_left -= len(members)
            ledger = await _ledger_from_discord(discord, channel_id, groups)
            new_parts.append(_with_ledger(part, ledger))
        rebuilt = {**message, "parts": new_parts}
        if request_metadata is not message.get("metadata"):
            rebuilt["metadata"] = request_metadata
        rechecked.append(rebuilt)
    return rechecked


def _with_ledger(part: dict, ledger: LedgeredText | None) -> dict:
    if ledger is None:
        return part
    return {**part, "metadata": {**(part.get("metadata") or {}), **ledger.metadata()}}


def _unledgered_brief(part: object) -> bool:
    return (
        isinstance(part, dict)
        and part.get("part_kind") == "user-prompt"
        and isinstance(part.get("content"), str)
    )


async def _notifications_ledger(
    text: str, discord, blocked_users, lookups_left: int
) -> tuple[LedgeredText | None, int]:
    """The ledger for a saved brief's notifications as Discord now
    describes them, and the lookups spent. No ledger when no mention or
    reply comes from a selective member, when the lookups would exceed
    ``lookups_left``, or when Discord could not be asked."""
    notifications = saved_notifications(text)
    addressed = [item for item in notifications if item.kind in ADDRESSED_KINDS]
    if not any(
        item.author_id in blocked_users.selective_user_ids for item in addressed
    ):
        return None, 0
    askable = [item for item in addressed if _askable(item)]
    if len(askable) > lookups_left:
        return None, 0
    restricted = blocked_users.restricted_user_ids
    segments: list[TextSegment] = []
    lookups = 0
    for notification in notifications:
        if not _askable(notification):
            segments.append(_unconfirmed_segment(notification, restricted))
            continue
        lookups += 1
        try:
            confirmed = await _confirmed_by_discord(discord, notification)
        except DiscordRESTError as error:
            logger.warning("legacy brief recheck stopped status=%s", error.status_code)
            return None, lookups
        facts = MessageFacts(notification.message_id, notification.author_id, confirmed)
        segments.append(TextSegment(len(notification.lines), (facts,)))
    return LedgeredText(text=text, segments=tuple(segments)), lookups


def _askable(notification: SavedNotification) -> bool:
    return (
        notification.kind in ADDRESSED_KINDS
        and notification.channel_id is not None
        and notification.message_id is not None
        and notification.author_id is not None
    )


def _unconfirmed_segment(
    notification: SavedNotification, restricted: frozenset[str]
) -> TextSegment:
    """A notification Discord was not asked about: a mention or reply as
    not addressed, a reaction as its reactor's, a summary unverified, the
    brief's own text plain, and any other kind unverified when it names a
    restricted member."""
    lines = len(notification.lines)
    if notification.kind is None:
        return TextSegment(lines, ())
    if notification.message_id is not None and notification.author_id is not None:
        facts = MessageFacts(
            notification.message_id, notification.author_id, addressed=False
        )
        return TextSegment(lines, (facts,))
    header = notification.lines[0]
    reactor = _REACTOR.search(header)
    reacted = _REACTED_MESSAGE.search(header, reactor.end()) if reactor else None
    if notification.kind == "reaction" and reacted is not None:
        return TextSegment(lines, (MessageFacts(reacted[1], reactor[1], False),))
    body = "\n".join(notification.lines)
    names_restricted = any(
        user_id in restricted for user_id in SNOWFLAKE_PATTERN.findall(body)
    )
    if (
        notification.kind in SUMMARIZING_KINDS
        or notification.kind in ADDRESSED_KINDS
        or notification.kind == "reaction"
        or names_restricted
    ):
        return TextSegment(lines, (), unverified=True)
    return TextSegment(lines, ())


async def _confirmed_by_discord(discord, notification: SavedNotification) -> bool:
    """Whether Discord shows the notification's message as the named
    author's, addressed to the bot. Raises DiscordRESTError when Discord
    could not be asked."""
    try:
        current = await discord.fetch_message(
            notification.channel_id, notification.message_id
        )
    except DiscordRESTError as error:
        if error.status_code not in MESSAGE_UNAVAILABLE_STATUSES:
            raise
        return False
    return (
        isinstance(current, ChannelMessage)
        and current.author_id == notification.author_id
        and current.addressed_to_bot
    )


def _tool_call_id(part: object) -> str | None:
    if not isinstance(part, dict):
        return None
    return part.get("tool_call_id")


def _unledgered_tool_return(part: object, tool_names: frozenset[str]) -> bool:
    return (
        isinstance(part, dict)
        and part.get("part_kind") == "tool-return"
        and part.get("tool_name") in tool_names
        and isinstance(part.get("content"), str)
        and ledger_from_metadata(part.get("metadata")) is None
    )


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


async def _ledger_from_discord(
    discord, channel_id: str, groups: list[SavedMessage]
) -> LedgeredText | None:
    """The ledger for these saved lines as Discord now describes each
    message; None when Discord could not be asked."""
    parts: list[tuple[str, tuple[MessageFacts, ...]]] = []
    for group in groups:
        if group.author_id is None:
            parts.append((group.text, ()))
            continue
        try:
            current = await discord.fetch_message(channel_id, group.message_id)
        except DiscordRESTError as error:
            if error.status_code not in MESSAGE_UNAVAILABLE_STATUSES:
                logger.warning(
                    "legacy history recheck stopped status=%s", error.status_code
                )
                return None
            current = None
        addressed = (
            isinstance(current, ChannelMessage)
            and current.author_id == group.author_id
            and current.addressed_to_bot
        )
        facts = MessageFacts(group.message_id, group.author_id, addressed)
        parts.append((group.text, (facts,)))
    return LedgeredText.from_parts(parts)
