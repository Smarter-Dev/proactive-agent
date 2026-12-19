"""Channel reads and wake briefs saved without a usable ledger, read back.

Older workers and the embedded bot saved what the model read as plain text,
in two formats:

- worker: transcript lines ``[id=…] A·name (uid=…): text`` and
  notifications headed ``[#name, channel_id=…] [HH:MM UTC, kind] ``;
- embedded bot: the same lines led by an ISO stamp
  (``[2026-12-18T10:01:00Z] [id=…] …``) and notifications headed
  ``[#name] [ISO stamp, kind] ``, or ``[#id] [ISO stamp, kind] `` for a
  channel with no name. Later versions add the channel id to a mention or
  reply-to-bot header: ``[#name] [channel_id=…] [ISO stamp, kind] ``.

The parsers here say what such text claims: which message, author and
channel a line or notification names. A claim is never proof. A message's
text can hold a newline followed by anything, including a line that looks
like the start of another message or notification. So a claim only decides
which messages to ask Discord about (legacy_recheck) and where withholding
has to start (optout_gate).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from proactive_agent.agent import MEMBER_LINE_PREFIX
from proactive_agent.transcript import BLOCKED_LINE, ISO_STAMP

# Notification kinds written from one message addressed to the bot.
ADDRESSED_KINDS = frozenset({"mention", "reply_to_bot"})
# Where any transcript line starts, author readable or not: a member line,
# a pre-uid line, or one whose metadata is damaged.
TRANSCRIPT_LINE_START = re.compile(r"^(?:\[[^\]\n]*\] )?\[id=")
# A notification line as a brief renders it: ``[#channel] [stamp, kind]
# body``, the stamp ``HH:MM UTC`` (worker) or ISO (embedded bot), the
# channel part absent for a notification with none, and an embedded bot's
# ``[channel_id=…]`` part optional. A channel's label is its name as Discord
# gives it, brackets included (a forum post titled ``Help [Python]``), so it
# runs to the first ``] `` that the rest of the header follows.
NOTIFICATION_HEADER = re.compile(
    r"^(?:\[#(?P<channel>[^\n]*?)\] )?"
    r"(?:\[channel_id=(?P<channel_id>[0-9]{15,22})\] )?"
    rf"\[(?P<stamp>\d{{2}}:\d{{2}} UTC|{ISO_STAMP}), (?P<kind>\w+)\] "
)
# A line that opens as a notification header does ("[#") but is none this
# parser reads: a format it does not know. It is no brief's own text.
UNRECOGNIZED_HEADER = re.compile(r"^\[#")
UNRECOGNIZED_HEADER_KIND = "unrecognized"
# The block of watch instructions that follows a full brief's notifications.
INSTRUCTIONS_HEADING = "YOUR WATCH INSTRUCTIONS BY CHANNEL:"
# A channel part as the worker wrote it (name and id) or as the embedded bot
# wrote it for a notification with no channel name (the id alone).
_CHANNEL_WITH_ID = re.compile(r"^.*, channel_id=([0-9]{15,22})$")
_CHANNEL_ID = re.compile(r"^[0-9]{15,22}$")
# On a notification's opening, all written by the bot except names and the
# quoted preview of the bot's own message: the sender's metadata, then the
# id of the message. The opening runs from the header line to the first line
# naming a sent message, since a preview holding a newline puts that id on a
# later line. A name can imitate the metadata only before the real one, so
# the last match on that line counts.
_SENT_MESSAGE = re.compile(r" (?:in|with) message id=([0-9]{15,22}) \(sent_at=")
_SENDER = re.compile(r"\(username [^,\n]*, id ([0-9]{15,22})")


@dataclass(frozen=True)
class SavedNotification:
    """One notification of a saved brief, or lines that belong to none
    (``kind`` None): its lines, and what its first line claims."""

    kind: str | None
    lines: tuple[str, ...]
    channel: str | None = None
    header_channel_id: str | None = None
    stamp: str | None = None
    message_id: str | None = None
    author_id: str | None = None

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def channel_id(self) -> str | None:
        """The channel id the header spells out; None when it gives only a
        name (or no channel)."""
        if self.header_channel_id is not None:
            return self.header_channel_id
        if self.channel is None:
            return None
        with_id = _CHANNEL_WITH_ID.match(self.channel)
        if with_id is not None:
            return with_id[1]
        return self.channel if _CHANNEL_ID.match(self.channel) else None


def saved_notifications(text: str) -> list[SavedNotification]:
    """The text's lines grouped by notification: a header line starts one,
    and it runs to the next header, the watch instructions, or the end.
    Lines before the first header, and the instructions, belong to none.
    Among those, a line that opens as a header but is none this parser reads
    starts a notification of UNRECOGNIZED_HEADER_KIND, so what follows it is
    never taken for the brief's own text."""
    blocks: list[tuple[re.Match | str | None, list[str]]] = []
    for line in text.split("\n"):
        header = NOTIFICATION_HEADER.match(line)
        if header is not None:
            blocks.append((header, [line]))
        elif line == INSTRUCTIONS_HEADING:
            blocks.append((None, [line]))
        elif _belongs_to_none(blocks) and UNRECOGNIZED_HEADER.match(line):
            blocks.append((UNRECOGNIZED_HEADER_KIND, [line]))
        elif not blocks:
            blocks.append((None, [line]))
        else:
            blocks[-1][1].append(line)
    return [_notification(header, lines) for header, lines in blocks]


def _belongs_to_none(blocks: list[tuple[re.Match | str | None, list[str]]]) -> bool:
    """Whether the next line, unless it starts a block, belongs to no
    notification: it is the text's first, or follows such lines."""
    return not blocks or blocks[-1][0] is None


def _notification(header: re.Match | str | None, lines: list[str]) -> SavedNotification:
    if header is None:
        return SavedNotification(None, tuple(lines))
    if header == UNRECOGNIZED_HEADER_KIND:
        return SavedNotification(UNRECOGNIZED_HEADER_KIND, tuple(lines))
    opening = _opening(lines)
    sent = list(_SENT_MESSAGE.finditer(opening))
    senders = list(_SENDER.finditer(opening, 0, sent[-1].start())) if sent else []
    return SavedNotification(
        header["kind"],
        tuple(lines),
        channel=header["channel"],
        header_channel_id=header["channel_id"],
        stamp=header["stamp"],
        message_id=sent[-1][1] if sent else None,
        author_id=senders[-1][1] if senders else None,
    )


def _opening(lines: list[str]) -> str:
    """The notification's lines up to the first that names a sent message;
    the header line alone when none does."""
    for index, line in enumerate(lines):
        if _SENT_MESSAGE.search(line):
            return "\n".join(lines[: index + 1])
    return lines[0]


@dataclass(frozen=True)
class SavedMessage:
    """One message's lines in a saved transcript, as the text claims them;
    no ids for lines no member line claims."""

    text: str
    author_id: str | None = None
    message_id: str | None = None


def saved_messages(text: str) -> list[SavedMessage]:
    """The transcript split into messages: a member line and the lines
    after it, up to the next line that starts like a transcript line or
    is BLOCKED_LINE, are one message. Any other line stands alone."""
    groups: list[SavedMessage] = []
    for line in text.split("\n"):
        stripped = line.lstrip()
        member = MEMBER_LINE_PREFIX.match(stripped)
        if member is not None:
            groups.append(SavedMessage(line, member["author_id"], member["message_id"]))
            continue
        starts_message = (
            TRANSCRIPT_LINE_START.match(stripped) is not None
            or stripped == BLOCKED_LINE
        )
        if groups and groups[-1].author_id is not None and not starts_message:
            last = groups[-1]
            groups[-1] = SavedMessage(
                f"{last.text}\n{line}", last.author_id, last.message_id
            )
            continue
        groups.append(SavedMessage(line))
    return groups
