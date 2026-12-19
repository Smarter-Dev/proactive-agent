"""Kai's mention and no-ping reply, saved by the embedded bot only as
notifications.

The full sample (embedded_sample) also holds both messages in a channel read
and a lookup, so it cannot show that a notification alone keeps them. These
histories are derived from each version of the sample with that channel
read, the lookups and the skim removed: the brief's notifications stay in
the brief, or move into the ``read_notifications`` result. Each keeps the
version's ledgers (whole, missing, or one segment short), with each line
count following the edits.

Two edits the bot's format allows (smarter-dev #7 r3): the bot's message
quoted in the reply notification holds a newline, which puts the reply's
own message id on the line after the header; and the channel is a forum
post titled ``Help [Python]``, so its label holds brackets. The header still
names the channel id.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest
from embedded_sample import (
    BOT,
    BOT_ANSWER,
    KAI,
    KAI_MENTION,
    KAI_NO_PING,
    MESSAGES,
    SUMMARIES_OF_HIDDEN_MESSAGES,
    UNLEDGERED_VERSIONS,
    VERSIONS,
    WITHHELD,
    contains,
    discord_records,
    imported_and_replayed,
    message_lines,
    sample_text,
    stored_history,
)
from worker_harness import Guild

from proactive_agent.message_privacy import LEDGER_KEY

# Positions in the sample: the brief, the read_notifications call and its
# result, and the agent's closing answer.
BRIEF, NOTIFICATIONS_CALL, NOTIFICATIONS_RESULT, CLOSING_ANSWER = 0, 9, 10, 11
BRIEF_PART = 1
# The brief's segments, in the bot's ledger: its opening lines, kai's
# mention, kai's reply, a recovery's opening line and its two messages, a
# watcher summary, then the watch instructions.
BRIEF_OPENING, MENTION, REPLY = 0, 1, 2
BRIEF_NOTIFICATIONS = slice(1, 7)
BRIEF_INSTRUCTIONS = 7
# The read_notifications result's segments: the tool's timestamp, the list's
# opening lines, a watcher summary.
RESULT_OPENING = slice(0, 2)
RESULT_SUMMARY = 2

SAVED_PREVIEW = '"the bot answers nia"'
MULTILINE_PREVIEW = '"the bot answers\nnia"'
SAVED_CHANNEL = "[#general] [channel_id="
FORUM_POST_CHANNEL = "[#Help [Python]] [channel_id="
FORUM_POST_TITLE = "Help [Python]"


@dataclass(frozen=True)
class SavedBlock:
    """Lines one segment of the bot's ledger describes, and that segment as
    this version of the sample saved it (None when the version lost it)."""

    text: str
    segment: dict | None


def saved_blocks(part: dict, metadata: object, reference_metadata: dict) -> list:
    """The part's text cut where the with-ledgers sample's segments cut it,
    each piece with this version's segment."""
    lines = part["content"].split("\n")
    own = metadata[LEDGER_KEY]["segments"] if isinstance(metadata, dict) else []
    blocks = []
    start = 0
    for index, segment in enumerate(reference_metadata[LEDGER_KEY]["segments"]):
        end = start + segment["lines"]
        blocks.append(
            SavedBlock(
                "\n".join(lines[start:end]), own[index] if index < len(own) else None
            )
        )
        start = end
    assert start == len(lines)
    return blocks


def ledger_metadata(blocks: list[SavedBlock], metadata: object) -> object:
    """This version's metadata for ``blocks``: none when it had none, else
    each kept segment counting its block's lines."""
    if not isinstance(metadata, dict):
        return metadata
    segments = [
        {**block.segment, "lines": block.text.count("\n") + 1}
        for block in blocks
        if block.segment is not None
    ]
    return {LEDGER_KEY: {**metadata[LEDGER_KEY], "segments": segments}}


def with_blocks(message: dict, part_index: int, blocks: list, metadata_owner: str):
    """``message`` with one part's text replaced by ``blocks``; the ledger
    is on the message (a brief) or on the part (a tool result)."""
    parts = list(message["parts"])
    part = parts[part_index]
    text = "\n".join(block.text for block in blocks)
    if metadata_owner == "message":
        parts[part_index] = {**part, "content": text}
        return {
            **message,
            "parts": parts,
            "metadata": ledger_metadata(blocks, message["metadata"]),
        }
    parts[part_index] = {
        **part,
        "content": text,
        "metadata": ledger_metadata(blocks, part["metadata"]),
    }
    return {**message, "parts": parts}


def edited(blocks: list[SavedBlock], replacements: dict[str, str]) -> list:
    edited_blocks = []
    for block in blocks:
        text = block.text
        for old, new in replacements.items():
            text = text.replace(old, new)
        edited_blocks.append(SavedBlock(text, block.segment))
    return edited_blocks


EDITS = {
    "multiline-preview": {SAVED_PREVIEW: MULTILINE_PREVIEW},
    "bracketed-forum-label": {SAVED_CHANNEL: FORUM_POST_CHANNEL},
    "both": {SAVED_PREVIEW: MULTILINE_PREVIEW, SAVED_CHANNEL: FORUM_POST_CHANNEL},
}
PLACEMENTS = ("brief", "read_notifications")


def notifications_only(
    sample_file: str, placement: str, replacements: dict[str, str]
) -> str:
    """The sample with its channel read, lookups and skim removed, and the
    brief's notifications, edited, either kept in the brief or moved into
    the read_notifications result."""
    reference = json.loads(sample_text(VERSIONS["with-ledgers"]))
    sample = json.loads(sample_text(sample_file))
    brief = sample[BRIEF]
    brief_blocks = saved_blocks(
        brief["parts"][BRIEF_PART], brief["metadata"], reference[BRIEF]["metadata"]
    )
    notifications = edited(brief_blocks[BRIEF_NOTIFICATIONS], replacements)
    if placement == "brief":
        kept = [brief_blocks[BRIEF_OPENING], *notifications, *brief_blocks[7:]]
        history = [
            with_blocks(brief, BRIEF_PART, kept, "message"),
            sample[CLOSING_ANSWER],
        ]
        return json.dumps(history)
    result = sample[NOTIFICATIONS_RESULT]
    result_blocks = saved_blocks(
        result["parts"][0],
        result["parts"][0]["metadata"],
        reference[NOTIFICATIONS_RESULT]["parts"][0]["metadata"],
    )
    brief_without_notifications = [
        brief_blocks[BRIEF_OPENING],
        brief_blocks[BRIEF_INSTRUCTIONS],
    ]
    result_with_notifications = [
        *result_blocks[RESULT_OPENING],
        *notifications,
        result_blocks[RESULT_SUMMARY],
    ]
    history = [
        with_blocks(brief, BRIEF_PART, brief_without_notifications, "message"),
        sample[NOTIFICATIONS_CALL],
        with_blocks(result, 0, result_with_notifications, "part"),
        sample[CLOSING_ANSWER],
    ]
    return json.dumps(history)


def kais_addressed_lines() -> list[str]:
    return [*message_lines(KAI_MENTION), *message_lines(KAI_NO_PING)]


def records_matching_the_preview(replacements: dict[str, str]) -> dict:
    """Discord's messages; the bot's answer holds the newline its quoted
    preview does."""
    if SAVED_PREVIEW not in replacements:
        return discord_records()
    return discord_records({BOT_ANSWER: MULTILINE_PREVIEW.strip('"')})


def test_the_derived_histories_hold_no_channel_read_lookup_or_skim():
    for sample_file in VERSIONS.values():
        for placement in PLACEMENTS:
            history = json.loads(notifications_only(sample_file, placement, {}))
            tools = [
                part["tool_name"]
                for message in history
                for part in message["parts"]
                if "tool_name" in part
            ]
            assert set(tools) <= {"read_notifications"}


def test_the_derived_ledgers_stay_whole_missing_or_short_as_sampled():
    for name, sample_file in VERSIONS.items():
        for placement in PLACEMENTS:
            history = json.loads(
                notifications_only(sample_file, placement, EDITS["both"])
            )
            for message in history:
                for part in message["parts"]:
                    owner = message if part.get("part_kind") == "user-prompt" else part
                    metadata = owner.get("metadata")
                    if not isinstance(metadata, dict) or not isinstance(
                        part.get("content"), str
                    ):
                        assert metadata is None or name != "missing-ledgers"
                        continue
                    counted = sum(
                        segment["lines"] for segment in metadata[LEDGER_KEY]["segments"]
                    )
                    lines = part["content"].count("\n") + 1
                    assert (counted == lines) is (name == "with-ledgers")


@pytest.mark.parametrize("edit", EDITS, ids=EDITS)
@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("sample_file", VERSIONS.values(), ids=VERSIONS)
async def test_a_mention_and_reply_saved_only_as_notifications_stay_visible(
    sample_file, placement, edit
):
    replacements = EDITS[edit]
    guild = Guild(records_matching_the_preview(replacements))

    model_inputs = await imported_and_replayed(
        guild, notifications_only(sample_file, placement, replacements)
    )

    for model_input in model_inputs:
        for line in kais_addressed_lines():
            assert contains(model_input, line), line
        for line in (*WITHHELD, *SUMMARIES_OF_HIDDEN_MESSAGES):
            assert not contains(model_input, line), line
    stored = stored_history(guild)
    for line in kais_addressed_lines():
        assert contains(stored, line), line
    for line in (*WITHHELD, *SUMMARIES_OF_HIDDEN_MESSAGES):
        assert not contains(stored, line), line


MENTION_NOW = f"<@{BOT}> kai's mention as Discord shows it now"
REPLY_NOW = "kai's no-ping reply as Discord shows it now"
BOT_ANSWER_NOW = "the bot's answer as Discord shows it now"
SAVED_ATTACHMENT = (
    "[attachment: kai-reply.png, "
    "url=https://cdn.discordapp.com/attachments/1/3/kai-reply.png]"
)
SAVED_REPLY_LINE = f"> {MESSAGES[KAI_NO_PING]['content']}"


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize(
    "sample_file", UNLEDGERED_VERSIONS.values(), ids=UNLEDGERED_VERSIONS
)
async def test_notifications_without_a_ledger_are_rebuilt_from_discord_now(
    sample_file, placement
):
    """Discord now holds edited texts of kai's mention and reply (still
    addressed to the bot) and of the bot's answer, and no attachment on the
    reply. The model sees the current texts, and none of the saved forum
    post title, quoted preview, continuation line or attachment."""
    guild = Guild(
        discord_records(
            {
                KAI_MENTION: MENTION_NOW,
                KAI_NO_PING: REPLY_NOW,
                BOT_ANSWER: BOT_ANSWER_NOW,
            }
        )
    )
    replacements = {
        **EDITS["both"],
        SAVED_REPLY_LINE: f"{SAVED_REPLY_LINE} {SAVED_ATTACHMENT}",
    }

    model_inputs = await imported_and_replayed(
        guild, notifications_only(sample_file, placement, replacements)
    )

    saved_only = (
        *kais_addressed_lines(),
        "the bot answers",
        FORUM_POST_TITLE,
        "kai-reply.png",
        *SUMMARIES_OF_HIDDEN_MESSAGES,
    )
    for model_input in model_inputs:
        assert contains(model_input, MENTION_NOW)
        assert contains(model_input, REPLY_NOW)
        for text in saved_only:
            assert not contains(model_input, text), text
    stored = stored_history(guild)
    for text in saved_only:
        assert not contains(stored, text), text


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("sample_file", VERSIONS.values(), ids=VERSIONS)
async def test_a_full_block_hides_the_notification_only_mention_and_reply(
    sample_file, placement
):
    guild = Guild(records_matching_the_preview(EDITS["both"]))

    model_inputs = await imported_and_replayed(
        guild,
        notifications_only(sample_file, placement, EDITS["both"]),
        listing={"user_ids": [KAI]},
    )

    for model_input in model_inputs:
        for line in kais_addressed_lines():
            assert not contains(model_input, line), line
    stored = stored_history(guild)
    for line in kais_addressed_lines():
        assert not contains(stored, line), line


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize(
    "sample_file", UNLEDGERED_VERSIONS.values(), ids=UNLEDGERED_VERSIONS
)
async def test_without_discord_a_notification_only_reply_stays_withheld(
    sample_file, placement
):
    """Discord fails for kai's reply: nothing can confirm it, so it and
    everything saved after it stay withheld."""
    guild = Guild(
        records_matching_the_preview(EDITS["both"]),
        failing_message_ids=frozenset({KAI_NO_PING}),
    )

    model_inputs = await imported_and_replayed(
        guild, notifications_only(sample_file, placement, EDITS["both"])
    )

    for model_input in model_inputs:
        for line in message_lines(KAI_NO_PING):
            assert not contains(model_input, line), line
        for line in (*WITHHELD, *SUMMARIES_OF_HIDDEN_MESSAGES):
            assert not contains(model_input, line), line


def test_kai_is_the_sampled_selective_member():
    assert MESSAGES[KAI_NO_PING]["author_id"] == KAI
    assert MESSAGES[KAI_MENTION]["author_id"] == KAI
