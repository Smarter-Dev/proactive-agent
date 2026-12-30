"""The opt-out gate at the writers: nothing about an opted-out member is kept.

Members who opt out of the assistant are on the blocked-users list. Model
input is already filtered (``discord.py``, ``runtime._without_blocked``); this
module is the one place the writers share:

- the ``remember`` tool refuses a note that names a blocked user's id;
- every history write blanks blocked authors' transcript lines and scrubs
  their ids from user-prompt and tool-return text, tool-call arguments and
  retry text;
- the memory block is scrubbed before it is rendered into the prompt.

``blocked_users`` is anything with ``is_blocked(user_id, message_id=None)``;
None blocks nobody (tests/evals).
"""

from __future__ import annotations

import json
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
from proactive_agent.saved_text import (
    ADDRESSED_KINDS,
    TRANSCRIPT_LINE_START,
    UNRECOGNIZED_HEADER_KIND,
    SavedNotification,
    saved_notifications,
)
from proactive_agent.transcript import BLOCKED_LINE

MENTION_PATTERN = re.compile(r"<@!?([0-9]{15,22})>")
# A memory tag, ``<id:username>`` (smarter-dev #104); one with no id is
# ``<:username>`` and has nothing to match.
MEMBER_TAG_PATTERN = re.compile(r"<([0-9]{1,22}):([^<>\n]{1,64})>")
SNOWFLAKE_PATTERN = re.compile(r"(?<![0-9])([0-9]{15,22})(?![0-9])")
# Kinds whose body was written from members' messages without saying which.
SUMMARIZING_KINDS = frozenset({"watcher_summary", "new_messages", "recovery"})
LEGACY_NOTIFICATION_WITHHELD = (
    "[notification withheld: saved before messages were checked against "
    "members' privacy settings]"
)
# What follows a withheld message or notification in a text saved without
# a ledger: a line inside the withheld text can look like the start of the
# next one, so nothing after it can be told apart from it.
LEGACY_REMAINDER_WITHHELD = (
    "[the rest of this saved text was withheld: which member wrote it "
    "could not be checked]"
)
# Tools whose result is free text written from several members' messages
# (agent.skim_messages): without a ledger, nothing says whose.
SUMMARIZING_TOOLS = frozenset({"skim_messages"})
LEGACY_SUMMARY_WITHHELD = (
    "[summary withheld: saved before the messages it was written from were "
    "checked against members' privacy settings]"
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


def blank_blocked_lines(
    text: str, blocked_users, *, withhold_unreadable: bool = True
) -> str:
    """A transcript-bearing text saved without a ledger, with opted-out
    members removed.

    The first transcript line (either saved format) whose message the list
    hides becomes BLOCKED_LINE, and everything after it is withheld behind
    LEGACY_REMAINDER_WITHHELD: its message may run on over several lines,
    and one of them may look like another member's line. Under any rule, a
    line that starts like a transcript line but whose author cannot be read
    is withheld the same way, unless ``withhold_unreadable`` is off. Blocked
    ids are scrubbed from the lines kept.
    """
    if blocked_users is None:
        return text
    lines = text.split("\n")
    kept: list[str] = []
    for position, line in enumerate(lines):
        if _transcript_line_withheld(
            line.lstrip(), blocked_users, withhold_unreadable=withhold_unreadable
        ):
            kept.append(BLOCKED_LINE)
            if position + 1 < len(lines):
                kept.append(LEGACY_REMAINDER_WITHHELD)
            break
        kept.append(scrub_blocked_ids(line, blocked_users))
    return "\n".join(kept)


def _transcript_line_withheld(
    line: str, blocked_users, *, withhold_unreadable: bool
) -> bool:
    """Whether the list hides the message this saved line starts. Nothing
    saved with it says it was addressed to the bot, so a selective member's
    line counts as not addressed."""
    member = MEMBER_LINE_PREFIX.match(line)
    if member is not None:
        return blocked_users.hides_message(
            member["author_id"], member["message_id"], addressed=False
        )
    return (
        withhold_unreadable
        and blocked_users.has_restrictions
        and TRANSCRIPT_LINE_START.match(line) is not None
    )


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
    """A text saved without a ledger, cut at the first notification it
    cannot vouch for, while any member has a privacy rule.

    A notification (saved_text.saved_notifications, either saved format)
    runs from its header line to the next header, the watch instructions,
    or the end of the text. The first one that cannot be vouched for
    becomes LEGACY_NOTIFICATION_WITHHELD, and everything after it is
    withheld behind LEGACY_REMAINDER_WITHHELD: its quoted text may hold a
    line that looks like the next notification's header. A summarizing kind
    cannot be vouched for, since nothing saved says whose messages it was
    written from; neither can a mention or reply whose author cannot be
    read, nor any kind that carries a restricted member's id, since nothing
    saved shows the message was addressed to the bot (legacy_recheck
    confirms such a mention with Discord before this runs, when it can).
    Neither notice is a header, so withholding again changes nothing.
    """
    if blocked_users is None or not blocked_users.has_restrictions:
        return text
    restricted = blocked_users.restricted_user_ids
    notifications = saved_notifications(text)
    kept: list[str] = []
    for position, notification in enumerate(notifications):
        if notification.kind is not None and not _vouched_for(notification, restricted):
            kept.append(LEGACY_NOTIFICATION_WITHHELD)
            if position + 1 < len(notifications):
                kept.append(LEGACY_REMAINDER_WITHHELD)
            break
        kept.extend(notification.lines)
    return "\n".join(kept)


def _vouched_for(notification: SavedNotification, restricted: frozenset[str]) -> bool:
    if notification.kind == UNRECOGNIZED_HEADER_KIND:
        return False
    if notification.kind in SUMMARIZING_KINDS:
        return False
    if notification.kind in ADDRESSED_KINDS and notification.author_id is None:
        return False
    return not any(
        user_id in restricted
        for user_id in SNOWFLAKE_PATTERN.findall(notification.text)
    )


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


def scrub_text(text: str, blocked_users) -> str:
    """A text saved without a ledger as the history scrub leaves it."""
    return _scrub_unledgered_text(text, blocked_users)


def _scrubbed_value(value, blocked_users):
    """A JSON value with blocked users taken out of every string in it, keys
    included, and a blocked user's numeric id replaced.

    The agent wrote these strings, so a line such as ``[#rules]`` or
    ``[id=3]`` is its own text and stays: only a line that names a hidden
    member's message is withheld.
    """
    if isinstance(value, str):
        return blank_blocked_lines(value, blocked_users, withhold_unreadable=False)
    if isinstance(value, dict):
        return {
            scrub_blocked_ids(key, blocked_users): _scrubbed_value(item, blocked_users)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_scrubbed_value(item, blocked_users) for item in value]
    if type(value) is int and 0 < value < 2**64 and _blocked(blocked_users, value):
        return "[blocked user]"
    return value


def _scrubbed_args(args, blocked_users):
    """A tool call's arguments, scrubbed; ``args`` itself when nothing matched.

    An object stays an object. A JSON string is checked decoded, so no escape
    hides a line, and re-encoded only when something matched, escaped so that
    half a surrogate pair can still be saved. A string that is not JSON, or
    holds a number or nesting Python will not read, is checked as the text
    it is.
    """
    if isinstance(args, str):
        try:
            decoded = json.loads(args)
            scrubbed = _scrubbed_value(decoded, blocked_users)
            return args if scrubbed == decoded else json.dumps(scrubbed)
        except (ValueError, RecursionError):
            pass
    scrubbed = _scrubbed_value(args, blocked_users)
    return args if scrubbed == args else scrubbed


def scrub_history(history: list[dict], blocked_users) -> list[dict]:
    """A copy of a serialized pydantic-ai history checked against the list.

    A part with a ``message_privacy`` ledger (a tool return's own metadata,
    or a brief's on its model request) is filtered message by message and
    its ledger updated to match; a picture's ledger covers its bytes, so a
    hidden one takes the whole result, picture included. An unledgered summary tool's result is
    withheld whole while any rule applies. Any other user-prompt or
    tool-return string content goes through blank_blocked_lines. Strings in a
    tool call's arguments and in a retry prompt lose hidden members' lines
    and ids (_scrubbed_value). Everything else is kept as is. The input is not
    mutated, and scrubbing a scrubbed history changes nothing.
    """
    if blocked_users is None:
        return history
    scrubbed = [_scrub_message(message, blocked_users) for message in history]
    return _without_hidden_reads_args(history, scrubbed)


def _without_hidden_reads_args(history: list[dict], scrubbed: list[dict]) -> list[dict]:
    """The arguments of a ``web_read`` whose result was just withheld: they
    hold the link, and with it the file's name, of that member's attachment."""
    hidden = {
        part.get("tool_call_id")
        for before, after in zip(history, scrubbed, strict=True)
        for part, kept in zip(
            before.get("parts") or (), after.get("parts") or (), strict=True
        )
        if isinstance(part, dict)
        and part.get("part_kind") == "tool-return"
        and part.get("tool_name") == "web_read"
        and part.get("content") != kept.get("content")
        and kept.get("content") == BLOCKED_LINE
    }
    if not hidden:
        return scrubbed
    return [
        {
            **message,
            "parts": [
                {**part, "args": {}}
                if isinstance(part, dict)
                and part.get("part_kind") == "tool-call"
                and part.get("tool_call_id") in hidden
                else part
                for part in message.get("parts") or ()
            ],
        }
        for message in scrubbed
    ]


def _scrub_message(message: dict, blocked_users) -> dict:
    parts = message.get("parts")
    if not isinstance(parts, list):
        return message
    request_metadata = message.get("metadata")
    brief_index = ledger_part_index(request_metadata)
    new_parts = []
    for index, part in enumerate(parts):
        kind = part.get("part_kind") if isinstance(part, dict) else None
        if kind == "tool-call":
            args = _scrubbed_args(part.get("args"), blocked_users)
            new_parts.append(
                part if args is part.get("args") else {**part, "args": args}
            )
            continue
        if kind == "retry-prompt":
            content = _scrubbed_value(part.get("content"), blocked_users)
            new_parts.append({**part, "content": content})
            continue
        if kind not in ("user-prompt", "tool-return"):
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
            if _holds_picture(part.get("content")):
                segments = ledger_from_metadata(part.get("metadata"))
                if segments is not None:
                    new_parts.append(_checked_picture(part, segments, blocked_users))
                    continue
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
            {**part, "content": _scrubbed_unledgered_content(part, blocked_users)}
        )
    scrubbed = {**message, "parts": new_parts}
    if "metadata" in message:
        scrubbed["metadata"] = request_metadata
    return scrubbed


def _holds_picture(content: object) -> bool:
    return isinstance(content, list) and any(
        isinstance(item, dict) and item.get("kind") == "binary" for item in content
    )


def _checked_picture(
    part: dict, segments: tuple[TextSegment, ...], blocked_users
) -> dict:
    """A ledgered picture result: withheld whole if the list hides any of it."""
    if any(segment_hidden(blocked_users, segment) for segment in segments):
        return _withheld(part)
    return {
        **part,
        "content": [
            scrub_blocked_ids(item, blocked_users) if isinstance(item, str) else item
            for item in part["content"]
        ],
    }


def _withheld(part: dict) -> dict:
    """The part with its content, and the members its ledger names, removed."""
    return {
        **part,
        "content": BLOCKED_LINE,
        "metadata": {**part["metadata"], **LedgeredText.plain(BLOCKED_LINE).metadata()},
    }


def without_members_files(history: list[dict], user_id: str) -> list[dict]:
    """The history without what ``web_read`` took from ``user_id``'s messages,
    or from messages nobody checked, its link included. A purge runs this
    before its fold: a picture cannot be searched or be told apart by the
    model rewriting the memory."""

    def theirs(part: object) -> bool:
        if not isinstance(part, dict) or part.get("tool_name") != "web_read":
            return False
        return part.get("part_kind") == "tool-return" and any(
            segment.unverified
            or any(facts.author_id == user_id for facts in segment.messages)
            for segment in ledger_from_metadata(part.get("metadata")) or ()
        )

    cleaned = [
        {
            **message,
            "parts": [
                _withheld(part) if theirs(part) else part
                for part in message.get("parts") or ()
            ],
        }
        for message in history
    ]
    return _without_hidden_reads_args(history, cleaned)


def _scrubbed_unledgered_content(part: dict, blocked_users):
    """The content of a part with no ledger that describes it. A summary
    tool's result is withheld whole under any rule: it names none of the
    members it was written from."""
    if (
        part.get("part_kind") == "tool-return"
        and part.get("tool_name") in SUMMARIZING_TOOLS
        and blocked_users.has_restrictions
    ):
        return LEGACY_SUMMARY_WITHHELD
    return _scrub_content(part.get("content"), blocked_users)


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
