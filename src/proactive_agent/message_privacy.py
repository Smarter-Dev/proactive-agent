"""Per-message privacy facts and the ledger that carries them across storage.

A member can allow only messages addressed to the bot (smarter-dev #2). The
decision needs three facts per message: its id, its author and whether it is
addressed to the bot. Those come from Discord's metadata when the message is
read, never from its text.

A model-visible text built from messages (a tool's transcript, a wake brief)
is ledgered: one segment per message, holding the number of lines it takes
and the facts of the messages it came from. The ledger is stored beside the
text as ``message_privacy`` metadata. Each later read checks every segment
against the current list, so a message that becomes hidden is replaced by one
BLOCKED_LINE and an addressed message stays readable. A multiline message is
one segment: a line inside its text that looks like a transcript line is never
read as a separate message.
"""

from __future__ import annotations

from dataclasses import dataclass

from proactive_agent.bot_identities import BotIdentities

LEDGER_KEY = "message_privacy"
# Discord's type for a reply, and the reference type of a plain reply (a
# forward has type 1 and confers nothing).
REPLY_MESSAGE_TYPE = 19
DEFAULT_REFERENCE_TYPE = 0


def addressed_to_bot(
    record: dict,
    bot: BotIdentities | str | None,
    referenced_author_id: str | None,
) -> bool:
    """Whether a raw Discord message is addressed to this bot.

    ``bot`` is the bot's identities, or its id alone; which id counts until
    when is ``BotIdentities``' rule. True for the bot in the message's
    ``mentions`` (Discord's parsed list, so a name in text, an id in a code
    block or @everyone do not count), or for a reply (type 19) whose
    referenced message the bot wrote, ping on or off. ``referenced_author_id``
    is None when that author is not known; the reply then does not count.
    """
    if not isinstance(bot, BotIdentities):
        bot = BotIdentities(bot)
    mentioned = [user.get("id") for user in record.get("mentions") or ()]
    if bot.mention_counts(mentioned, record.get("id"), record.get("content")):
        return True
    reference = record.get("message_reference") or {}
    return (
        int(record.get("type", 0)) == REPLY_MESSAGE_TYPE
        and reference.get("type", DEFAULT_REFERENCE_TYPE) == DEFAULT_REFERENCE_TYPE
        and reference.get("message_id") is not None
        and bot.reply_counts(referenced_author_id, reference["message_id"])
    )


@dataclass(frozen=True)
class MessageFacts:
    """What the privacy decision needs to know about one Discord message."""

    message_id: str
    author_id: str
    addressed: bool

    def to_record(self) -> dict:
        return {
            "id": self.message_id,
            "author_id": self.author_id,
            "addressed": self.addressed,
        }

    @classmethod
    def from_record(cls, record: object) -> MessageFacts:
        if not isinstance(record, dict):
            raise ValueError("message facts must be an object")
        message_id = record.get("id")
        author_id = record.get("author_id")
        addressed = record.get("addressed")
        if not isinstance(message_id, str) or not isinstance(author_id, str):
            raise ValueError("message facts need string id and author_id")
        if not isinstance(addressed, bool):
            raise ValueError("message facts need a boolean addressed")
        return cls(message_id=message_id, author_id=author_id, addressed=addressed)


def segment_hidden(blocked_users, segment: TextSegment) -> bool:
    """Whether the current list withholds this segment: an unverified one
    under any rule, otherwise when any of its messages is hidden."""
    if blocked_users is None:
        return False
    if segment.unverified and blocked_users.has_restrictions:
        return True
    return any(message_hidden(blocked_users, facts) for facts in segment.messages)


def message_hidden(blocked_users, facts: MessageFacts) -> bool:
    """The current list's decision for one message; None hides nothing."""
    return blocked_users is not None and blocked_users.hides_message(
        facts.author_id, facts.message_id, addressed=facts.addressed
    )


@dataclass(frozen=True)
class TextSegment:
    """``lines`` consecutive lines of a text, written from ``messages``.

    ``unverified``: written from members' messages whose sources were not
    checked (a watcher summary read while no member had a privacy rule);
    withheld as soon as any rule applies.
    """

    lines: int
    messages: tuple[MessageFacts, ...]
    unverified: bool = False

    def to_record(self) -> dict:
        record = {
            "lines": self.lines,
            "messages": [facts.to_record() for facts in self.messages],
        }
        if self.unverified:
            record["unverified"] = True
        return record

    @classmethod
    def from_record(cls, record: object) -> TextSegment:
        if not isinstance(record, dict):
            raise ValueError("a segment must be an object")
        lines = record.get("lines")
        messages = record.get("messages")
        unverified = record.get("unverified", False)
        if not isinstance(lines, int) or isinstance(lines, bool) or lines < 1:
            raise ValueError("a segment needs a positive line count")
        if not isinstance(messages, list):
            raise ValueError("a segment needs a message list")
        if not isinstance(unverified, bool):
            raise ValueError("a segment's unverified mark must be a boolean")
        return cls(
            lines=lines,
            messages=tuple(MessageFacts.from_record(item) for item in messages),
            unverified=unverified,
        )


@dataclass(frozen=True)
class LedgeredText:
    """A model-visible text and the segment ledger that describes it."""

    text: str
    segments: tuple[TextSegment, ...]

    @classmethod
    def from_parts(
        cls, parts: list[tuple[str, tuple[MessageFacts, ...]]]
    ) -> LedgeredText:
        """Join ``(text, facts)`` parts with newlines, one segment each."""
        return cls(
            text="\n".join(text for text, _ in parts),
            segments=tuple(
                TextSegment(lines=text.count("\n") + 1, messages=facts)
                for text, facts in parts
            ),
        )

    @classmethod
    def joined(cls, pieces: list[LedgeredText]) -> LedgeredText:
        """The texts on consecutive lines, each keeping its segments."""
        return cls(
            text="\n".join(piece.text for piece in pieces),
            segments=tuple(segment for piece in pieces for segment in piece.segments),
        )

    @classmethod
    def unverified(cls, text: str) -> LedgeredText:
        """A text written from members' messages nobody checked."""
        return cls(
            text=text,
            segments=(
                TextSegment(lines=text.count("\n") + 1, messages=(), unverified=True),
            ),
        )

    @classmethod
    def plain(cls, text: str) -> LedgeredText:
        """A text written from no Discord message (headers, notices)."""
        return cls.from_parts([(text, ())])

    def metadata(self) -> dict:
        return {
            LEDGER_KEY: {"segments": [segment.to_record() for segment in self.segments]}
        }

    def request_metadata(self, part_index: int) -> dict:
        """The ledger as a model request's metadata, naming which of its
        parts (the brief) it describes: a user-prompt part has no metadata
        of its own."""
        ledger = self.metadata()[LEDGER_KEY]
        return {LEDGER_KEY: {"part": part_index, **ledger}}

    def message_ids(self) -> set[str]:
        return {
            facts.message_id for segment in self.segments for facts in segment.messages
        }

    def __add__(self, other: LedgeredText) -> LedgeredText:
        """The two texts on consecutive lines."""
        return LedgeredText(
            text=f"{self.text}\n{other.text}",
            segments=(*self.segments, *other.segments),
        )


def ledger_from_metadata(metadata: object) -> tuple[TextSegment, ...] | None:
    """The segments stored in a part's metadata; None when absent or invalid."""
    if not isinstance(metadata, dict):
        return None
    ledger = metadata.get(LEDGER_KEY)
    if not isinstance(ledger, dict) or not isinstance(ledger.get("segments"), list):
        return None
    try:
        return tuple(TextSegment.from_record(item) for item in ledger["segments"])
    except ValueError:
        return None


def ledger_part_index(metadata: object) -> int | None:
    """Which part of a model request its ledger describes; None when the
    request carries no valid ledger."""
    if ledger_from_metadata(metadata) is None:
        return None
    part_index = metadata[LEDGER_KEY].get("part")
    if not isinstance(part_index, int) or isinstance(part_index, bool):
        return None
    return part_index if part_index >= 0 else None


def ledger_matches(text: str, segments: tuple[TextSegment, ...]) -> bool:
    return sum(segment.lines for segment in segments) == text.count("\n") + 1
