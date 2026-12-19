"""The embedded bot's own saved history, imported and replayed by the worker.

The sample (embedded_sample) is imported from the guild history key, woken
on twice (each wake saved), reloaded by a fresh worker and woken on again.
Every model input and the stored history are checked against the facts.
"""

from __future__ import annotations

import pytest
from embedded_sample import (
    BOT,
    FACTS,
    GUILD,
    KAI,
    KAI_MENTION,
    KAI_NO_PING,
    MESSAGES,
    SHOWN,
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

from proactive_agent.keys import legacy_history_key


def test_the_sample_names_the_ids_this_test_expects():
    assert GUILD == "333333333333333333"
    assert FACTS["redis_key"] == legacy_history_key(GUILD)
    assert FACTS["blocked_list_for_the_check"]["directed_only_user_ids"] == [KAI]
    assert MESSAGES[KAI_MENTION]["addressed_to_bot"]
    assert MESSAGES[KAI_NO_PING]["addressed_to_bot"]


@pytest.mark.parametrize("sample_file", VERSIONS.values(), ids=VERSIONS)
async def test_the_embedded_bots_saved_history_through_two_saves_and_a_reload(
    sample_file,
):
    guild = Guild(discord_records())

    model_inputs = await imported_and_replayed(guild, sample_text(sample_file))

    for model_input in model_inputs:
        for line in SHOWN:
            assert contains(model_input, line), line
        for line in (*WITHHELD, *SUMMARIES_OF_HIDDEN_MESSAGES):
            assert not contains(model_input, line), line
    stored = stored_history(guild)
    for line in (*WITHHELD, *SUMMARIES_OF_HIDDEN_MESSAGES):
        assert not contains(stored, line), line


ASIDE = "1555912300953600012"
ASIDE_NOW_A_MENTION = f"<@{BOT}> kai now asks the bot about the lease scan"
MENTION_NOW_AN_ASIDE = "kai edited this to stop asking the bot"


@pytest.mark.parametrize(
    "sample_file", UNLEDGERED_VERSIONS.values(), ids=UNLEDGERED_VERSIONS
)
async def test_saved_text_without_a_ledger_is_shown_as_discord_shows_it_now(
    sample_file,
):
    """With no ledger to trust, what the model sees and the evidence it was
    checked against both come from Discord's current response: kai has
    edited the old aside into a real mention of the bot, and the old mention
    into an aside. The aside edited into a mention is shown as edited, the
    mention edited into an aside is withheld, and neither message's saved
    text survives."""
    guild = Guild(
        discord_records({ASIDE: ASIDE_NOW_A_MENTION, KAI_MENTION: MENTION_NOW_AN_ASIDE})
    )

    model_inputs = await imported_and_replayed(guild, sample_text(sample_file))

    saved_text = (*message_lines(ASIDE), *message_lines(KAI_MENTION))
    for model_input in model_inputs:
        assert contains(model_input, ASIDE_NOW_A_MENTION)
        assert not contains(model_input, MENTION_NOW_AN_ASIDE)
        for line in (*saved_text, *SUMMARIES_OF_HIDDEN_MESSAGES):
            assert not contains(model_input, line), line
    stored = stored_history(guild)
    for line in (*saved_text, MENTION_NOW_AN_ASIDE):
        assert not contains(stored, line), line
