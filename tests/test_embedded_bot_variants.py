"""The embedded bot's notification format variants, imported and replayed by
the worker.

Each variant (embedded_sample.VARIANT_FACTS) is one of the bot's saved
histories with only its notification headers changed, as the bot's tests
read them (smarter-dev #7). Each is imported from the guild history key,
woken on twice (each wake saved), reloaded by a fresh worker and woken on
again; every model input and the stored history are checked.

Two variants put kai's mention and no-ping reply in a thread whose title
ola wrote, and ola is the only member with a rule: the title must never be
read, while every member's message stays.
"""

from __future__ import annotations

import pytest
from embedded_sample import (
    CHANNEL,
    FACTS,
    GUILD,
    KAI,
    SHOWN,
    SUMMARIES_OF_HIDDEN_MESSAGES,
    VARIANT_FACTS,
    WITHHELD,
    contains,
    discord_records,
    imported_and_replayed,
    nias_new_mention,
    sample_text,
    stored_history,
)
from notifications_only_sample import kais_addressed_lines
from worker_harness import TEXT_CHANNEL, Guild

from proactive_agent.keys import legacy_history_key

OLD_NAMED_HEADER = "embedded_guild_history_old_named_header.json"
OLD_NUMERIC_HEADER = "embedded_guild_history_old_numeric_header.json"
MULTILINE_PREVIEW = "embedded_guild_history_multiline_preview.json"
BRACKETED_THREAD_LABEL = "embedded_guild_history_bracketed_thread_label.json"
OLDER_FORMATS = {
    "old-named-header": OLD_NAMED_HEADER,
    "old-numeric-header": OLD_NUMERIC_HEADER,
    "multiline-preview": MULTILINE_PREVIEW,
    "bracketed-thread-label": BRACKETED_THREAD_LABEL,
}
OWNER_TITLE_SAMPLES = {
    "missing-ledger": "embedded_guild_history_owner_restricted_title_missing_ledger.json",
    "malformed-ledger": (
        "embedded_guild_history_owner_restricted_title_malformed_ledger.json"
    ),
}
# The headers of kai's mention and no-ping reply, as each variant saved
# them and as the worker rebuilds them from Discord.
KAIS_NOTIFICATION_STAMPS = (
    "[2026-10-03T12:00:13Z, mention]",
    "[2026-10-03T12:00:14Z, reply_to_bot]",
)

# The reply's saved quote of the bot's two-line answer. Discord's answer is
# one line, so its second line was the bot's notification text alone.
MULTILINE_QUOTE = "\n".join(
    VARIANT_FACTS[MULTILINE_PREVIEW]["never_copied_from_the_notification"]
)
PREVIEW_SECOND_LINE = VARIANT_FACTS[MULTILINE_PREVIEW][
    "never_copied_from_the_notification"
][1]
# Words a variant's headers or quotes carried that no model may read.
NEVER_READ = {
    OLD_NAMED_HEADER: (),
    OLD_NUMERIC_HEADER: (),
    MULTILINE_PREVIEW: (MULTILINE_QUOTE, PREVIEW_SECOND_LINE),
    BRACKETED_THREAD_LABEL: tuple(VARIANT_FACTS[BRACKETED_THREAD_LABEL]["never_read"]),
}

OLA_FACTS = VARIANT_FACTS[OWNER_TITLE_SAMPLES["missing-ledger"]]
OLA = OLA_FACTS["title_author_id"]
OLAS_TITLE = OLA_FACTS["never_read"][0]
OLAS_FORUM = "666666666666666666"
OLAS_THREAD = {
    "id": CHANNEL,
    "name": OLAS_TITLE,
    "type": 11,
    "guild_id": GUILD,
    "parent_id": OLAS_FORUM,
    "owner_id": OLA,
}
OLA_OPTED_OUT = {
    "user_ids": OLA_FACTS["blocked_list_for_the_check"]["user_ids"],
    "directed_only_user_ids": OLA_FACTS["blocked_list_for_the_check"][
        "directed_only_user_ids"
    ],
}
NOBODY_RESTRICTED: dict = {}
EVERY_MEMBERS_LINE = (*SHOWN, *WITHHELD)


def test_the_variants_are_the_ones_this_test_expects():
    assert set(VARIANT_FACTS) == {
        *OLDER_FORMATS.values(),
        *OWNER_TITLE_SAMPLES.values(),
    }
    for facts in VARIANT_FACTS.values():
        assert facts["from"].startswith("embedded_guild_history_mixed")
    assert OLA not in {KAI, FACTS["other_member_id"], FACTS["bot_user_id"]}
    assert OLA_FACTS["blocked_list_for_the_check"]["user_ids"] == [OLA]
    assert VARIANT_FACTS[OWNER_TITLE_SAMPLES["malformed-ledger"]]["never_read"] == [
        OLAS_TITLE
    ]
    for sample_file in OWNER_TITLE_SAMPLES.values():
        assert OLAS_TITLE in sample_text(sample_file)
    assert MULTILINE_QUOTE.replace("\n", "\\n") in sample_text(MULTILINE_PREVIEW)


def assert_never_read(texts: list[str], words: tuple[str, ...]) -> None:
    for text in texts:
        for line in words:
            assert not contains(text, line), line


# -- formats older bots wrote ------------------------------------------------


@pytest.mark.parametrize("sample_file", OLDER_FORMATS.values(), ids=OLDER_FORMATS)
async def test_an_older_format_keeps_kais_mention_and_reply(sample_file):
    """Kai allows only messages addressed to the bot. Discord confirms the
    mention and the no-ping reply; the aside, the summaries of kai's other
    messages and whatever only the header carried stay out."""
    guild = Guild(discord_records())

    model_inputs = await imported_and_replayed(guild, sample_text(sample_file))

    stored = stored_history(guild)
    for text in (*model_inputs, stored):
        for line in (*kais_addressed_lines(), *KAIS_NOTIFICATION_STAMPS):
            assert contains(text, line), line
    assert_never_read(
        [*model_inputs, stored],
        (*WITHHELD, *SUMMARIES_OF_HIDDEN_MESSAGES, *NEVER_READ[sample_file]),
    )


async def test_an_older_header_whose_name_two_channels_share_is_withheld():
    """``[#general]`` names no channel id, and the guild has two channels
    named general: the notification cannot be tied to either, so neither
    copy of kai's words in it is read."""
    second_general = {**TEXT_CHANNEL, "id": "444444444444444445"}
    guild = Guild(discord_records(), listed_channels=[TEXT_CHANNEL, second_general])
    assert VARIANT_FACTS[OLD_NAMED_HEADER]["guild_channels_by_name"] == {
        "general": [CHANNEL]
    }

    model_inputs = await imported_and_replayed(guild, sample_text(OLD_NAMED_HEADER))

    assert_never_read(
        [*model_inputs, stored_history(guild)],
        (*KAIS_NOTIFICATION_STAMPS, *WITHHELD, *SUMMARIES_OF_HIDDEN_MESSAGES),
    )


# -- a thread whose title ola wrote ------------------------------------------


def olas_thread_guild() -> Guild:
    return Guild(
        discord_records(),
        channel=OLAS_THREAD,
        listed_channels=[
            {"id": OLAS_FORUM, "name": "plans", "type": 15, "guild_id": GUILD}
        ],
    )


def assert_every_message_kept_without_olas_title(texts: list[str]) -> None:
    for text in texts:
        for line in EVERY_MEMBERS_LINE:
            assert contains(text, line), line
        assert not contains(text, OLAS_TITLE)
        assert contains(text, f"[#{CHANNEL}]")


@pytest.mark.parametrize(
    "sample_file", OWNER_TITLE_SAMPLES.values(), ids=OWNER_TITLE_SAMPLES
)
async def test_olas_title_is_never_read_once_ola_has_opted_out(sample_file):
    """Ola opted out before the import; kai and nia have no rule, so each
    of their messages stays, and only ola's title goes."""
    guild = olas_thread_guild()

    model_inputs = await imported_and_replayed(
        guild, sample_text(sample_file), listing=OLA_OPTED_OUT
    )

    assert_every_message_kept_without_olas_title([*model_inputs, stored_history(guild)])


@pytest.mark.parametrize(
    "sample_file", OWNER_TITLE_SAMPLES.values(), ids=OWNER_TITLE_SAMPLES
)
async def test_olas_title_leaves_when_ola_opts_out_after_a_save(sample_file):
    """The worker imports and saves the history while nobody has a rule,
    title and all; ola then opts out. The next wake, its save and a fresh
    worker's reload hold no copy of the title, and every message stays."""
    guild = olas_thread_guild()
    await guild.redis.set(legacy_history_key(GUILD), sample_text(sample_file))
    await guild.set_list(**NOBODY_RESTRICTED)
    importer = await guild.worker()
    before_the_switch = await importer.wake(nias_new_mention(), list_channels=True)
    await guild.set_list(**OLA_OPTED_OUT)
    after_the_switch = await importer.wake(nias_new_mention(), list_channels=True)
    stored_after_the_switch = stored_history(guild)
    await importer.stop()
    reloaded = await guild.worker()
    after_reload = await reloaded.wake(nias_new_mention(), list_channels=True)
    await reloaded.stop()

    assert contains(before_the_switch, OLAS_TITLE)
    assert_every_message_kept_without_olas_title(
        [
            after_the_switch,
            stored_after_the_switch,
            after_reload,
            stored_history(guild),
        ]
    )
