"""The opt-out gate at the writers: nothing about an opted-out member is kept.

Members who opt out of the assistant are on the blocked-users list. Model
input is already filtered (``discord.py``, ``runtime._without_blocked``); this
module is the one place the writers share:

- the ``remember`` tool refuses a note that names a blocked user's id;
- every history write blanks blocked authors' transcript lines and scrubs
  their ids from user-prompt and tool-return text;
- the memory block is scrubbed before it is rendered into the prompt.

``blocked_users`` is anything with ``is_blocked(user_id, message_id=None)``;
None blocks nobody (tests/evals).
"""

from __future__ import annotations

import re

from proactive_agent.agent import MEMBER_LINE_PREFIX
from proactive_agent.message_privacy import (
    LEDGER_KEY,
    LedgeredText,
    TextSegment,
    ledger_from_metadata,
    ledger_matches,
    ledger_part_index,
    segment_hidden,
)
from proactive_agent.transcript import BLOCKED_LINE

MENTION_PATTERN = re.compile(r"<@!?([0-9]{15,22})>")
# A memory tag, ``<id:username>`` (smarter-dev #104); one with no id is
# ``<:username>`` and has nothing to match.
MEMBER_TAG_PATTERN = re.compile(r"<([0-9]{1,22}):([^<>\n]{1,64})>")
SNOWFLAKE_PATTERN = re.compile(r"(?<![0-9])([0-9]{15,22})(?![0-9])")
_LINE_MESSAGE_ID = re.compile(r"^\[id=([0-9]+)\]")
# A notification line as the brief renders it: ``[#channel] [HH:MM UTC,
# kind] body`` (the channel part is absent for a notification with none).
NOTIFICATION_HEADER = re.compile(r"^(?:\[#[^\]\n]*\] )?\[\d{2}:\d{2} UTC, (\w+)\] ")
# The block of watch instructions that follows a full brief's notifications.
INSTRUCTIONS_HEADING = "YOUR WATCH INSTRUCTIONS BY CHANNEL:"
# Kinds whose body was written from members' messages without saying which.
SUMMARIZING_KINDS = frozenset({"watcher_summary", "new_messages", "recovery"})
LEGACY_NOTIFICATION_WITHHELD = (
    "[notification withheld: saved before messages were checked against "
    "members' privacy settings]"
)
# The memory fields the web returns as free text (blob and its sections).
_MEMORY_TEXT_FIELDS = ("content", "behavior", "personality", "facts")


def _blocked(blocked_users, user_id, message_id=None) -> bool:
    return blocked_users is not None and blocked_users.is_blocked(
        str(user_id), message_id
    )


def scrub_blocked_ids(text: str, blocked_users) -> str:
    """Blocked users' ids out of the text.

    `<@id>`/`<@!id>` become `@[blocked user]`, a bare id `[blocked user]`,
    and a memory tag `<id:username>` goes whole, name included, as
    `[blocked user]`.
    """
    if blocked_users is None:
        return text

    def tag(match: re.Match) -> str:
        return "[blocked user]" if _blocked(blocked_users, match[1]) else match[0]

    def mention(match: re.Match) -> str:
        return "@[blocked user]" if _blocked(blocked_users, match[1]) else match[0]

    def bare(match: re.Match) -> str:
        return "[blocked user]" if _blocked(blocked_users, match[1]) else match[0]

    text = MEMBER_TAG_PATTERN.sub(tag, text)
    text = MENTION_PATTERN.sub(mention, text)
    return SNOWFLAKE_PATTERN.sub(bare, text)


def names_blocked_user(text: str, blocked_users) -> bool:
    """Whether the text carries a blocked user's id (mention or bare)."""
    return scrub_blocked_ids(text, blocked_users) != text


def blank_blocked_lines(text: str, blocked_users) -> str:
    """A transcript-bearing text with opted-out members removed.

    A line render_transcript_line wrote for a blocked author becomes
    BLOCKED_LINE, and the continuation lines of that message (content holding
    newlines) go with it, up to the next transcript line. Every other
    appearance of a blocked id is scrubbed.
    """
    if blocked_users is None:
        return text
    kept: list[str] = []
    in_blocked_message = False
    for line in text.split("\n"):
        stripped = line.lstrip()
        member = MEMBER_LINE_PREFIX.match(stripped)
        if member is not None:
            message_id = _LINE_MESSAGE_ID.match(stripped)[1]
            # Nothing saved with an unledgered line says it was addressed to
            # the bot, so a selective member's line is withheld.
            in_blocked_message = blocked_users.hides_message(
                member[3], message_id, addressed=False
            )
            if in_blocked_message:
                kept.append(BLOCKED_LINE)
                continue
        elif stripped.startswith("[id=") or stripped == BLOCKED_LINE:
            in_blocked_message = False
        elif in_blocked_message:
            continue
        kept.append(scrub_blocked_ids(line, blocked_users))
    return "\n".join(kept)


def filter_ledgered_text(
    text: str, segments: tuple[TextSegment, ...], blocked_users
) -> LedgeredText | None:
    """The text with every segment the current list hides made one
    BLOCKED_LINE, and blocked ids scrubbed from the rest.

    A hidden segment's ledger entry loses its message facts, so the hidden
    ids leave the metadata too. None when the ledger does not describe the
    text (the caller then treats it as an unledgered record).
    """
    if not segments or not ledger_matches(text, segments):
        return None
    lines = text.split("\n")
    kept_texts: list[str] = []
    kept_segments: list[TextSegment] = []
    start = 0
    for segment in segments:
        segment_lines = lines[start : start + segment.lines]
        start += segment.lines
        if segment_hidden(blocked_users, segment):
            kept_texts.append(BLOCKED_LINE)
            kept_segments.append(TextSegment(lines=1, messages=()))
            continue
        kept_texts.extend(
            scrub_blocked_ids(line, blocked_users) for line in segment_lines
        )
        kept_segments.append(segment)
    return LedgeredText(text="\n".join(kept_texts), segments=tuple(kept_segments))


def withhold_unchecked_notifications(text: str, blocked_users) -> str:
    """A text saved without a ledger with every notification it cannot
    vouch for replaced by LEGACY_NOTIFICATION_WITHHELD, while any member
    has a privacy rule.

    A notification runs from its header line to the next header, the watch
    instructions, or the end of the text. A summarizing kind is withheld
    whole: nothing saved says whose messages it was written from. Any other
    kind is withheld when it carries a restricted member's id: nothing saved
    shows the message was addressed to the bot (legacy_recheck confirms such
    a mention with Discord before this runs, when it can). The notice line
    is no header, so withholding again changes nothing.
    """
    if blocked_users is None or not blocked_users.has_restrictions:
        return text
    restricted = blocked_users.restricted_user_ids
    kept: list[str] = []
    for kind, lines in notification_blocks(text):
        body = "\n".join(lines)
        names_restricted = any(
            user_id in restricted for user_id in SNOWFLAKE_PATTERN.findall(body)
        )
        if kind is not None and (kind in SUMMARIZING_KINDS or names_restricted):
            kept.append(LEGACY_NOTIFICATION_WITHHELD)
        else:
            kept.extend(lines)
    return "\n".join(kept)


def notification_blocks(text: str) -> list[tuple[str | None, list[str]]]:
    """The text's lines grouped as (kind, lines): one group per
    notification, and None for lines that belong to no notification."""
    blocks: list[tuple[str | None, list[str]]] = []
    for line in text.split("\n"):
        header = NOTIFICATION_HEADER.match(line)
        if header is not None:
            blocks.append((header[1], [line]))
        elif line == INSTRUCTIONS_HEADING or not blocks:
            blocks.append((None, [line]))
        else:
            blocks[-1][1].append(line)
    return blocks


def _scrub_unledgered_text(text: str, blocked_users) -> str:
    return blank_blocked_lines(
        withhold_unchecked_notifications(text, blocked_users), blocked_users
    )


def _scrub_content(content, blocked_users):
    if isinstance(content, str):
        return _scrub_unledgered_text(content, blocked_users)
    if isinstance(content, list):
        return [
            _scrub_unledgered_text(item, blocked_users)
            if isinstance(item, str)
            else item
            for item in content
        ]
    return content


def scrub_history(history: list[dict], blocked_users) -> list[dict]:
    """A copy of a serialized pydantic-ai history checked against the list.

    A part with a ``message_privacy`` ledger (a tool return's own metadata,
    or a brief's on its model request) is filtered message by message and
    its ledger updated to match. Any other user-prompt or tool-return string
    content goes through blank_blocked_lines. Everything else is kept as
    is. The input is not mutated.
    """
    if blocked_users is None:
        return history
    return [_scrub_message(message, blocked_users) for message in history]


def _scrub_message(message: dict, blocked_users) -> dict:
    parts = message.get("parts")
    if not isinstance(parts, list):
        return message
    request_metadata = message.get("metadata")
    brief_index = ledger_part_index(request_metadata)
    new_parts = []
    for index, part in enumerate(parts):
        if not isinstance(part, dict) or part.get("part_kind") not in (
            "user-prompt",
            "tool-return",
        ):
            new_parts.append(part)
            continue
        if index == brief_index:
            kept = _filtered_by_ledger(part, request_metadata, blocked_users)
            if kept is not None:
                new_parts.append({**part, "content": kept.text})
                request_metadata = {
                    **request_metadata,
                    **kept.request_metadata(index),
                }
                continue
            request_metadata = _without_ledger(request_metadata)
        if part.get("part_kind") == "tool-return":
            kept = _filtered_by_ledger(part, part.get("metadata"), blocked_users)
            if kept is not None:
                new_parts.append(
                    {
                        **part,
                        "content": kept.text,
                        "metadata": {**part["metadata"], **kept.metadata()},
                    }
                )
                continue
            if ledger_from_metadata(part.get("metadata")) is not None or (
                isinstance(part.get("metadata"), dict)
                and LEDGER_KEY in part["metadata"]
            ):
                part = {**part, "metadata": _without_ledger(part["metadata"])}
        new_parts.append(
            {**part, "content": _scrub_content(part.get("content"), blocked_users)}
        )
    scrubbed = {**message, "parts": new_parts}
    if "metadata" in message:
        scrubbed["metadata"] = request_metadata
    return scrubbed


def _filtered_by_ledger(
    part: dict, metadata: object, blocked_users
) -> LedgeredText | None:
    """The part's text filtered by its ledger; None when it has no ledger
    that describes its text."""
    segments = ledger_from_metadata(metadata)
    content = part.get("content")
    if segments is None or not isinstance(content, str):
        return None
    return filter_ledgered_text(content, segments, blocked_users)


def _without_ledger(metadata: object) -> object:
    """The metadata without a ledger that no longer describes its text: the
    text is read as unledgered from then on. None when nothing else is left."""
    if not isinstance(metadata, dict) or LEDGER_KEY not in metadata:
        return metadata
    rest = {key: value for key, value in metadata.items() if key != LEDGER_KEY}
    return rest or None


def drop_blocked_lines(text: str, blocked_users) -> str | None:
    """The text without every line that names a blocked user; the other
    lines byte-for-byte. None when nothing (but whitespace) is left."""
    if blocked_users is None:
        return text
    kept = "".join(
        line
        for line in text.splitlines(keepends=True)
        if not names_blocked_user(line, blocked_users)
    )
    return kept if kept.strip() else None


def scrub_memory(memory: dict | None, blocked_users) -> dict | None:
    """A prompt copy of the web's memory bundle without opted-out members.

    Matching the bot: in the blob (content, behavior, personality) every line
    naming a blocked user is dropped, and a field left empty becomes None; a
    note whose content or channel name names one is dropped whole. Stored
    data is never changed.
    """
    if not memory or blocked_users is None:
        return memory
    scrubbed = dict(memory)
    for key in _MEMORY_TEXT_FIELDS:
        if isinstance(scrubbed.get(key), str):
            scrubbed[key] = drop_blocked_lines(scrubbed[key], blocked_users)
    notes = scrubbed.get("notes")
    if notes:
        scrubbed["notes"] = [
            note
            for note in notes
            if not any(
                isinstance(note.get(key), str)
                and names_blocked_user(note[key], blocked_users)
                for key in ("content", "channel_name")
            )
        ]
    return scrubbed
