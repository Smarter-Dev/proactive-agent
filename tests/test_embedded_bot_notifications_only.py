"""Kai's mention and no-ping reply, saved by the embedded bot only as
notifications (notifications_only_sample), stay visible on every read."""

from __future__ import annotations

import json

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
    stored_history,
)
from notifications_only_sample import (
    EDITS,
    FORUM_POST_TITLE,
    PLACEMENTS,
    kais_addressed_lines,
    notifications_only,
    records_matching_the_preview,
)
from worker_harness import Guild

from proactive_agent.message_privacy import LEDGER_KEY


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
