"""Saved history rechecked against the current list on every read.

``scrub_history`` runs on every load, every save and before every wake. A
tool return with a ``message_privacy`` ledger is filtered message by message
and its ledger updated; one without (written before this change) keeps only
what its line shows: a selective member's line is withheld, since nothing
saved says it was addressed to the bot.
"""

from __future__ import annotations

import json

from pydantic_ai.messages import ModelMessagesTypeAdapter
from selective_fixture import (
    ALLOWED_TEXTS,
    ASIDE_SUMMARY_TEXT,
    ASIDE_TEXT,
    HIDDEN_TEXTS,
    KAI,
    LEGACY_MENTION,
    LEGACY_MODE,
    LEGACY_NIA_MENTION,
    LEGACY_SUMMARY,
    MENTION,
    MENTION_TEXT,
    NIA_TEXT,
    NO_PING_REPLY,
    brief_text,
    legacy_brief,
    privacy_list,
    stored_channel_read,
    stored_skim,
    switch_list,
    tool_return,
)

from proactive_agent.message_privacy import ledger_from_metadata, ledger_matches
from proactive_agent.optout_gate import (
    LEGACY_NOTIFICATION_WITHHELD,
    LEGACY_REMAINDER_WITHHELD,
    LEGACY_SUMMARY_WITHHELD,
    scrub_history,
)


def assert_only_allowed(text: str) -> None:
    for allowed in ALLOWED_TEXTS:
        assert allowed in text, allowed
    for hidden in HIDDEN_TEXTS:
        assert hidden not in text, hidden
    assert NIA_TEXT in text


async def test_switching_to_selective_keeps_the_mention_and_the_no_ping_reply():
    blocked, api = await privacy_list()
    stored = await stored_channel_read(blocked)
    assert ASIDE_TEXT in tool_return(stored)["content"]

    await switch_list(blocked, api, directed_only_user_ids=[KAI])
    scrubbed = scrub_history(stored, blocked)

    part = tool_return(scrubbed)
    assert_only_allowed(part["content"])
    segments = ledger_from_metadata(part["metadata"])
    assert ledger_matches(part["content"], segments)
    kept_ids = {facts.message_id for s in segments for facts in s.messages}
    assert {MENTION, NO_PING_REPLY} <= kept_ids
    for hidden_id in ("810000000000000001", "810000000000000006", "810000000000000007"):
        assert hidden_id not in json.dumps(part)


async def test_a_second_save_and_reload_still_shows_both_allowed_messages():
    blocked, api = await privacy_list()
    stored = await stored_channel_read(blocked)
    await switch_list(blocked, api, directed_only_user_ids=[KAI])

    once = scrub_history(stored, blocked)
    reloaded = json.loads(
        ModelMessagesTypeAdapter.dump_json(
            ModelMessagesTypeAdapter.validate_python(once)
        )
    )
    twice = scrub_history(reloaded, blocked)

    assert twice == once
    assert_only_allowed(tool_return(twice)["content"])


async def test_widening_back_to_all_does_not_bring_hidden_messages_back():
    blocked, api = await privacy_list(directed_only_user_ids=[KAI])
    stored = await stored_channel_read(blocked)

    await switch_list(blocked, api, all_from={KAI: "2026-12-19T00:00:00+00:00"})
    scrubbed = scrub_history(stored, blocked)

    assert_only_allowed(tool_return(scrubbed)["content"])


async def test_widening_keeps_older_ordinary_messages_read_before_hidden():
    """Read while kai allowed everything, then tightened and widened again:
    messages from before the widening stay hidden unless addressed."""
    blocked, api = await privacy_list()
    stored = await stored_channel_read(blocked)

    await switch_list(blocked, api, all_from={KAI: "2026-12-19T00:00:00+00:00"})

    assert_only_allowed(tool_return(scrub_history(stored, blocked))["content"])


async def test_a_full_block_hides_even_the_mention():
    blocked, api = await privacy_list()
    stored = await stored_channel_read(blocked)

    await switch_list(blocked, api, user_ids=[KAI])
    content = tool_return(scrub_history(stored, blocked))["content"]

    for allowed in ALLOWED_TEXTS:
        assert allowed not in content
    assert KAI not in content
    assert NIA_TEXT in content


async def test_a_prior_opt_out_hides_messages_from_before_it():
    blocked, api = await privacy_list()
    stored = await stored_channel_read(blocked)

    await switch_list(
        blocked,
        api,
        read_from={KAI: "2026-12-19T00:00:00+00:00"},
        directed_only_user_ids=[KAI],
    )
    content = tool_return(scrub_history(stored, blocked))["content"]

    for allowed in ALLOWED_TEXTS:
        assert allowed not in content
    assert NIA_TEXT in content


async def test_an_unledgered_read_withholds_every_line_of_a_selective_member():
    blocked, api = await privacy_list()
    stored = await stored_channel_read(blocked, ledgered=False)

    await switch_list(blocked, api, directed_only_user_ids=[KAI])
    content = tool_return(scrub_history(stored, blocked))["content"]

    for text in (*ALLOWED_TEXTS, *HIDDEN_TEXTS):
        assert text not in content, text
    # Any line after kai's first may be part of kai's message.
    assert NIA_TEXT not in content
    assert LEGACY_REMAINDER_WITHHELD in content


async def test_a_ledger_that_does_not_match_its_text_is_read_as_unledgered():
    blocked, api = await privacy_list()
    stored = await stored_channel_read(blocked)
    part = tool_return(stored)
    part["metadata"]["message_privacy"]["segments"][0]["lines"] = 5

    await switch_list(blocked, api, directed_only_user_ids=[KAI])
    content = tool_return(scrub_history(stored, blocked))["content"]

    for text in (*ALLOWED_TEXTS, *HIDDEN_TEXTS):
        assert text not in content, text
    assert LEGACY_REMAINDER_WITHHELD in content


async def test_without_selective_rules_an_unledgered_read_is_unchanged():
    blocked, _api = await privacy_list()
    stored = await stored_channel_read(blocked, ledgered=False)

    assert scrub_history(stored, blocked) == stored


async def test_an_unledgered_skim_summary_is_withheld_once_any_rule_applies():
    """The summary names no ids, so nothing in its text says whose messages
    it was written from."""
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])

    scrubbed = scrub_history(stored_skim(ASIDE_SUMMARY_TEXT, None), blocked)

    assert tool_return(scrubbed)["content"] == LEGACY_SUMMARY_WITHHELD


async def test_a_skim_summary_whose_ledger_does_not_match_is_withheld():
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])
    mismatched = {
        "message_privacy": {
            "segments": [
                {
                    "lines": 3,
                    "messages": [{"id": MENTION, "author_id": KAI, "addressed": True}],
                }
            ]
        }
    }

    scrubbed = scrub_history(stored_skim(ASIDE_SUMMARY_TEXT, mismatched), blocked)

    part = tool_return(scrubbed)
    assert part["content"] == LEGACY_SUMMARY_WITHHELD
    assert ledger_from_metadata(part["metadata"]) is None


async def test_without_rules_an_unledgered_skim_summary_is_kept():
    blocked, _ = await privacy_list()
    stored = stored_skim(ASIDE_SUMMARY_TEXT, None)

    assert scrub_history(stored, blocked) == stored


async def test_withholding_a_skim_summary_is_stable_across_saves():
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])
    once = scrub_history(stored_skim(ASIDE_SUMMARY_TEXT, None), blocked)

    assert scrub_history(once, blocked) == once


# -- briefs saved before ledgers ----------------------------------------------


async def test_a_legacy_summary_is_withheld_once_any_rule_applies():
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])

    scrubbed = scrub_history(legacy_brief(LEGACY_MODE, LEGACY_SUMMARY), blocked)

    text = brief_text(scrubbed)
    assert ASIDE_SUMMARY_TEXT not in text
    assert LEGACY_NOTIFICATION_WITHHELD in text
    assert "Monitoring mode changed to active." in text
    # The summary's text may run on with a line that looks like a heading.
    assert "YOUR WATCH INSTRUCTIONS BY CHANNEL:" not in text
    assert LEGACY_REMAINDER_WITHHELD in text


async def test_a_legacy_notification_naming_a_restricted_member_is_withheld():
    """Nothing saved shows it was addressed; its whole body goes, and every
    line after it, since any of them may be part of its quote."""
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])

    scrubbed = scrub_history(legacy_brief(LEGACY_NIA_MENTION, LEGACY_MENTION), blocked)

    text = brief_text(scrubbed)
    assert NIA_TEXT in text
    assert "> second line" in text
    assert MENTION_TEXT not in text
    assert "YOUR WATCH INSTRUCTIONS BY CHANNEL:" not in text


async def test_legacy_notifications_read_as_saved_without_rules():
    blocked, _ = await privacy_list()
    stored = legacy_brief(LEGACY_SUMMARY, LEGACY_MENTION)

    assert scrub_history(stored, blocked) == stored


async def test_withholding_a_legacy_brief_is_stable_across_saves():
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])
    once = scrub_history(legacy_brief(LEGACY_SUMMARY, LEGACY_MENTION), blocked)

    assert scrub_history(once, blocked) == once
