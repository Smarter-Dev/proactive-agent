"""Channel names in saved and queued text, shown only while Discord shows
they may be.

A thread's name is its title, the words of the member who started it, not
of whoever wrote a message in it. A notification about kai's mention in
nia's forum post names the post in its header, and the ledger that says
the mention is kai's and addressed to the bot says nothing about the title.
The worker's own channel list, watch-instruction headings and
``channel_details`` results name threads the same way. A text saved while
nia allowed everything still holds her title after she opts out or allows
only messages addressed to the bot.

So each channel name in such a saved line is shown only when Discord
shows now that it may be (in saved history whether or not any member has a
rule, since a name the channel no longer has is stale either way; in idle
and dream summaries and queued notifications while any member has one): it
is the channel's current
name, and the channel is not a thread (its name is the admins'), or is a
thread whose owner's rules do not hide its title (title_hidden). Any other
name (an old name, a hidden title, a thread with no owner, a channel
Discord could not be asked about, one past this wake's lookups) is
replaced by the channel's id. A notification header that names
its channel only by name keeps it when the name is one of the guild's
listed channels (threads are never listed), and gets
UNCHECKED_CHANNEL_NAME otherwise.

A name never holds a newline, so a replacement keeps every line and a
ledger still describes its text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from proactive_agent.discord import DiscordRESTError
from proactive_agent.saved_text import NOTIFICATION_HEADER

logger = logging.getLogger(__name__)

THREAD_CHANNEL_TYPES = frozenset({10, 11, 12})
# Discord requests one wake may spend on channel names (one per channel,
# one for the guild's channel list).
MAX_CHANNEL_LOOKUPS_PER_WAKE = 25
UNCHECKED_CHANNEL_NAME = "a channel whose name could not be checked"
# Tool results that name channels as the lines below do.
CHANNEL_NAMING_TOOLS = frozenset(
    {"read_notifications", "list_channels", "channel_details"}
)
_CHANNEL_ID_GROUP = r"(?P<id>[0-9]{15,22})"
# A post's label in the channel list (runtime.thread_label,
# runtime.forum_post_label): its title, then where it is. Channel and forum
# names hold no spaces, so the last such suffix is the label's own.
_POST_PLACE = r" \((?:thread in #|post in forum #)[^\n]*\)"
# Lines that name a channel and give its id, the name in group ``name``:
# a watch-instructions heading, the channel list's lines (brief.py),
# channel_details' first line, and list_channels' lines without a channel
# list (agent.render_channel_list). A post's line gives its title alone
# when the label says where the post is, and the whole label otherwise.
_NAMED_WITH_ID = (
    re.compile(
        r"^WATCH INSTRUCTIONS FOR #(?P<name>.*) \(channel_id=(?P<id>[0-9]{15,22})\):$"
    ),
    re.compile(
        r"^- (?:new )?channel #(?P<name>.*) \(channel_id=(?P<id>[0-9]{15,22})\)$"
    ),
    re.compile(
        rf"^- (?:new )?post: (?P<name>.*){_POST_PLACE} \(channel_id={_CHANNEL_ID_GROUP}\)$"
    ),
    re.compile(r"^- (?:new )?post: (?P<name>.*) \(channel_id=(?P<id>[0-9]{15,22})\)$"),
    re.compile(
        r"^- (?:new )?forum #(?P<name>.*), whose posts are each a channel of "
        r"yours, sharing these watch instructions \(channel_id=(?P<id>[0-9]{15,22})\)$"
    ),
    re.compile(
        rf"^- switched off: the post (?P<name>.*){_POST_PLACE}; you no longer watch "
        rf"it.* \(channel_id={_CHANNEL_ID_GROUP}\)$"
    ),
    re.compile(
        r"^- switched off: the (?:channel #|forum #|post )(?P<name>.*?); you no "
        r"longer watch it.* \(channel_id=(?P<id>[0-9]{15,22})\)$"
    ),
    re.compile(r"^#(?P<name>.*) \(channel_id (?P<id>[0-9]{15,22})\): "),
    re.compile(r"^- (?P<id>[0-9]{15,22}) — #(?P<name>.*)$"),
)
# The worker's notification label: ``name, channel_id=…``.
_WORKER_LABEL = re.compile(r"^(?P<name>.*), channel_id=(?P<id>[0-9]{15,22})$")
_CHANNEL_ID = re.compile(r"^[0-9]{15,22}$")


def title_hidden(thread: dict, blocked_users) -> bool:
    """Whether a thread's title is withheld: it is its author's words, never
    addressed to the bot, so a member who opted out or allows only
    addressed messages has it hidden. While any member has a rule, a thread
    whose owner Discord does not give has it hidden too: nobody can be
    shown to allow it."""
    if blocked_users is None or not blocked_users.has_restrictions:
        return False
    owner_id = thread.get("owner_id")
    return owner_id is None or blocked_users.hides_message(
        owner_id, thread.get("id"), addressed=False
    )


@dataclass(frozen=True)
class ChannelLabel:
    """A channel's name in one line: where it is, and the channel's id when
    the line gives it."""

    start: int
    end: int
    name: str
    channel_id: str | None


def channel_label(line: str) -> ChannelLabel | None:
    """The channel name the line shows; None when it shows none, or only
    the channel's id."""
    header = NOTIFICATION_HEADER.match(line)
    if header is not None:
        return _header_label(header)
    for pattern in _NAMED_WITH_ID:
        named = pattern.match(line)
        if named is not None:
            return _label(*named.span("name"), named["name"], named["id"])
    return None


def _header_label(header: re.Match) -> ChannelLabel | None:
    """The embedded bot's ``[channel_id=…]`` field names the channel, so
    when it is there the whole label is a name to check against it (an
    all-digit title, or one shaped like the worker's label, included); it
    shows no name only when it is that id. Without the field, a label that
    is an id alone (older embedded bots) shows none, and the worker's
    ``name, channel_id=…`` label gives both."""
    channel = header["channel"]
    if channel is None:
        return None
    start, end = header.span("channel")
    if header["channel_id"] is not None:
        return _label(start, end, channel, header["channel_id"])
    worker_label = _WORKER_LABEL.match(channel)
    if worker_label is not None:
        name = worker_label["name"]
        return _label(start, start + len(name), name, worker_label["id"])
    if _CHANNEL_ID.match(channel) or channel == UNCHECKED_CHANNEL_NAME:
        return None
    return _label(start, end, channel, None)


def _label(
    start: int, end: int, name: str, channel_id: str | None
) -> ChannelLabel | None:
    if name == channel_id:
        return None
    return ChannelLabel(start, end, name, channel_id)


@dataclass(frozen=True)
class ShownChannels:
    """Channel names that may be shown: with their channel's id, and, for a
    header that gives no id, alone."""

    names_with_ids: frozenset[tuple[str, str]] = frozenset()
    names: frozenset[str] = frozenset()

    def replacement(self, label: ChannelLabel) -> str | None:
        """What the label's name becomes; None when it is shown."""
        if label.channel_id is not None:
            shown = (label.channel_id, label.name) in self.names_with_ids
            return None if shown else label.channel_id
        return None if label.name in self.names else UNCHECKED_CHANNEL_NAME


def channel_naming_texts(history: list[dict]) -> list[str]:
    """Every saved text whose lines may name channels: a brief (any user
    prompt) and the result of a tool in CHANNEL_NAMING_TOOLS."""
    return [
        part["content"]
        for message in history
        for part in message.get("parts") or ()
        if _names_channels(part)
    ]


def _names_channels(part: object) -> bool:
    if not isinstance(part, dict) or not isinstance(part.get("content"), str):
        return False
    if part.get("part_kind") == "user-prompt":
        return True
    return (
        part.get("part_kind") == "tool-return"
        and part.get("tool_name") in CHANNEL_NAMING_TOOLS
    )


def labels_in(texts: list[str]) -> list[ChannelLabel]:
    return [
        label
        for text in texts
        for line in text.split("\n")
        if (label := channel_label(line)) is not None
    ]


def with_unshown_names_replaced(
    history: list[dict], shown: ShownChannels
) -> list[dict]:
    """A copy of the serialized history in which every channel name not in
    ``shown`` is replaced. The input is not mutated."""
    return [_message_with_names_replaced(message, shown) for message in history]


def _message_with_names_replaced(message: dict, shown: ShownChannels) -> dict:
    parts = message.get("parts")
    if not isinstance(parts, list) or not any(_names_channels(p) for p in parts):
        return message
    return {
        **message,
        "parts": [
            {
                **part,
                "content": text_with_unshown_names_replaced(part["content"], shown),
            }
            if _names_channels(part)
            else part
            for part in parts
        ],
    }


def text_with_unshown_names_replaced(text: str, shown: ShownChannels) -> str:
    return "\n".join(_line_with_name_replaced(line, shown) for line in text.split("\n"))


def _line_with_name_replaced(line: str, shown: ShownChannels) -> str:
    label = channel_label(line)
    if label is None:
        return line
    replacement = shown.replacement(label)
    if replacement is None:
        return line
    return line[: label.start] + replacement + line[label.end :]


def channel_names_withheld(history: list[dict], blocked_users) -> list[dict]:
    """The history with every channel name replaced while any member has a
    rule: for a reader that cannot ask Discord (the idle fold, the dream)."""
    if blocked_users is None or not blocked_users.has_restrictions:
        return history
    return with_unshown_names_replaced(history, ShownChannels())


class ChannelNameCheck:
    """Which channel names may be shown, asked of Discord within one wake's
    lookups. ``known_channels`` are channels already read this wake, by
    id."""

    def __init__(
        self,
        discord,
        blocked_users,
        guild_id: str,
        *,
        known_channels: dict[str, dict] | None = None,
        max_lookups: int = MAX_CHANNEL_LOOKUPS_PER_WAKE,
    ):
        self._discord = discord
        self._blocked_users = blocked_users
        self._guild_id = guild_id
        self._lookups_left = max_lookups
        self._shown_name_by_id = {
            channel_id: self._shown_name(channel)
            for channel_id, channel in (known_channels or {}).items()
        }
        self._listed_names: frozenset[str] | None = None

    async def shown(self, labels: list[ChannelLabel]) -> ShownChannels:
        names_with_ids = set()
        names = set()
        for label in labels:
            if label.channel_id is not None:
                if await self.name_shown(label.channel_id, label.name):
                    names_with_ids.add((label.channel_id, label.name))
            elif await self.name_listed(label.name):
                names.add(label.name)
        return ShownChannels(frozenset(names_with_ids), frozenset(names))

    async def name_shown(self, channel_id: str, name: str) -> bool:
        """Whether ``name`` may be shown for the channel: it is the channel's
        current name, and that name may be shown. False when Discord could
        not be asked or this wake's lookups are spent."""
        return name == await self._current_shown_name(channel_id)

    async def _current_shown_name(self, channel_id: str) -> str | None:
        if channel_id in self._shown_name_by_id:
            return self._shown_name_by_id[channel_id]
        if self._lookups_left < 1:
            return None
        self._lookups_left -= 1
        try:
            channel = await self._discord.channel(channel_id)
        except DiscordRESTError as error:
            logger.warning("channel name check failed status=%s", error.status_code)
            shown_name = None
        else:
            shown_name = self._shown_name(channel)
        self._shown_name_by_id[channel_id] = shown_name
        return shown_name

    async def name_listed(self, name: str) -> bool:
        """Whether the name is one of the guild's listed channels' (never a
        thread's); False when the list could not be read."""
        if self._listed_names is None:
            if self._lookups_left < 1:
                return False
            self._lookups_left -= 1
            self._listed_names = await self._read_listed_names()
        return name in self._listed_names

    async def _read_listed_names(self) -> frozenset[str]:
        try:
            listing = await self._discord.guild_channels(self._guild_id)
        except DiscordRESTError as error:
            logger.warning("channel list read failed status=%s", error.status_code)
            return frozenset()
        return frozenset(
            channel["name"]
            for channel in listing
            if isinstance(channel.get("name"), str)
            and channel.get("type") not in THREAD_CHANNEL_TYPES
        )

    def _shown_name(self, channel: dict) -> str | None:
        """The channel's current name when it may be shown; None otherwise."""
        name = channel.get("name")
        if not isinstance(name, str) or str(channel.get("guild_id")) != self._guild_id:
            return None
        if channel.get("type") not in THREAD_CHANNEL_TYPES:
            return name
        return None if title_hidden(channel, self._blocked_users) else name


async def withhold_unshown_channel_names(
    history: list[dict],
    discord,
    blocked_users,
    *,
    guild_id: str,
    known_channels: dict[str, dict] | None = None,
    max_lookups: int = MAX_CHANNEL_LOOKUPS_PER_WAKE,
) -> list[dict]:
    """A copy of the serialized history with every channel name Discord
    does not show may be shown replaced. It runs whether or not any member
    has a rule: a saved name the channel no longer has (a renamed channel,
    a thread title saved by an older bot) is stale either way. Without a
    loaded list nothing is checked. The input is not mutated."""
    if blocked_users is None:
        return history
    labels = labels_in(channel_naming_texts(history))
    if not labels:
        return history
    check = ChannelNameCheck(
        discord,
        blocked_users,
        guild_id,
        known_channels=known_channels,
        max_lookups=max_lookups,
    )
    return with_unshown_names_replaced(history, await check.shown(labels))
