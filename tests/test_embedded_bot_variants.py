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

A seventh keeps the plain ``[#general]`` headers but saved ola's title as
the channel's label in the brief's watch heading and in a ``list_channels``
result. The channel is now a text channel named general, so that label is
stale: whether ola has opted out or nobody has a rule, it must read as the
channel's current name or its id after import, save, reload and the idle
summary.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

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
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from worker_harness import TEXT_CHANNEL, Guild, WorkerDiscord

from proactive_agent.history import (
    DebouncedHistoryWriter,
    GuildHistoryRepository,
    oldest_verbatim_at,
)
from proactive_agent.idle import AGE_FOLD_AT, IDLE_WINDOW, IdleHistoryCompactor
from proactive_agent.keys import legacy_history_key
from proactive_agent.queue import RedisWakeQueue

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
OWNER_TITLED_SAVED_LABELS = "embedded_guild_history_owner_titled_saved_labels.json"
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
        OWNER_TITLED_SAVED_LABELS,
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
    assert SAVED_LABELS_FACTS["title_author_id"] == OLA
    assert SAVED_LABELS_FACTS["never_read"] == [OLAS_TITLE]
    for saved_label in SAVED_LABELS_FACTS["saved_labels"].values():
        assert contains(sample_text(OWNER_TITLED_SAVED_LABELS), saved_label)
    assert "metadata" in saved_list_return(sample_text(OWNER_TITLED_SAVED_LABELS))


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


# -- ola's title saved as the channel's label --------------------------------

SAVED_LABELS_FACTS = VARIANT_FACTS[OWNER_TITLED_SAVED_LABELS]
# What the stale label may read as: the channel's current name, or its id.
CURRENT_LABELS = (TEXT_CHANNEL["name"], CHANNEL)
LABEL_CHOICES = {"ola-opted-out": OLA_OPTED_OUT, "nobody-restricted": NOBODY_RESTRICTED}


def saved_list_return(saved_by_the_bot: str) -> dict:
    history = json.loads(saved_by_the_bot)
    return next(
        part
        for message in history
        for part in message["parts"]
        if part["part_kind"] == "tool-return" and part["tool_name"] == "list_channels"
    )


def without_list_metadata(saved_by_the_bot: str) -> str:
    """The sample with its ``list_channels`` result as a plain return: the
    channel read's message metadata it inherited removed."""
    history = json.loads(saved_by_the_bot)
    return json.dumps(
        [
            {
                **message,
                "parts": [
                    {key: value for key, value in part.items() if key != "metadata"}
                    if part["part_kind"] == "tool-return"
                    and part["tool_name"] == "list_channels"
                    else part
                    for part in message["parts"]
                ],
            }
            for message in history
        ]
    )


LIST_FORMS = {
    "as-saved": sample_text(OWNER_TITLED_SAVED_LABELS),
    "plain-list-return": without_list_metadata(sample_text(OWNER_TITLED_SAVED_LABELS)),
}


def current_heading(label: str) -> str:
    return f"WATCH INSTRUCTIONS FOR #{label} (channel_id={CHANNEL}):"


def current_list_line(label: str) -> str:
    return f"- {CHANNEL} \u2014 #{label}"


def holds(text: str, line: str) -> bool:
    """Whether stored JSON holds ``line``, its em dash escaped or not."""
    return line in text or contains(text, line)


def assert_labels_current_and_every_message_kept(texts: list[str]) -> None:
    for text in texts:
        assert not contains(text, OLAS_TITLE)
        assert any(contains(text, current_heading(label)) for label in CURRENT_LABELS)
        assert any(holds(text, current_list_line(label)) for label in CURRENT_LABELS), (
            "the list_channels line"
        )
        for line in (
            *EVERY_MEMBERS_LINE,
            *kais_addressed_lines(),
            *KAIS_NOTIFICATION_STAMPS,
        ):
            assert contains(text, line), line


async def idle_summary_input(guild: Guild, sweep_at: float, expected: str) -> str:
    """What the idle sweep sends the summarizer once the guild has been
    quiet past the idle window, as stored JSON."""
    repository = GuildHistoryRepository(guild.redis, guild.api)
    writer = DebouncedHistoryWriter(
        repository, guild.api, debounce_seconds=0, blocked_users=guild.blocked
    )
    summarized: list[list[ModelMessage]] = []

    async def summarize(_guild_id, messages, _warm) -> tuple[str, dict]:
        summarized.append(list(messages))
        return "kai and nia talked in a channel", {}

    discord = WorkerDiscord(
        guild.records, channel=guild.channel, listed_channels=guild.listed_channels
    ).client(guild.blocked)
    compactor = IdleHistoryCompactor(
        guild.redis,
        RedisWakeQueue(guild.redis, consumer_name="test"),
        repository,
        writer,
        summarize=summarize,
        api=guild.api,
        model_id="agent-model",
        discord=discord,
        clock=lambda: sweep_at,
        blocked_users=guild.blocked,
    )
    outcome = await compactor.sweep_once()
    await writer.close(timeout=1)
    await discord.close()
    assert outcome == {GUILD: expected}
    assert len(summarized) == 1
    return ModelMessagesTypeAdapter.dump_json(summarized[0]).decode()


@pytest.mark.parametrize("list_form", LIST_FORMS.values(), ids=LIST_FORMS)
@pytest.mark.parametrize("listing", LABEL_CHOICES.values(), ids=LABEL_CHOICES)
@pytest.mark.parametrize(
    ("delay", "expected"),
    [(IDLE_WINDOW, "folded"), (AGE_FOLD_AT, "folded (aged)")],
    ids=["idle", "aged"],
)
async def test_a_saved_stale_label_changes_only_under_a_rule(
    listing, list_form, delay, expected, monkeypatch
):
    """The bot saved ola's title as the label of a channel that is now a
    text channel named general. Imported, saved, reloaded and summarized
    when idle: under ola's opt-out the brief's watch heading and the
    list_channels line name the channel by its current name or id, as the
    title was never seen as its name; with no rule at all the saved history
    keeps them as saved. Kai's mention and no-ping reply, and every other
    message, stay."""
    guild = Guild(discord_records())

    # Anchor both the replay writes and the sweep to the fixture. Otherwise
    # the age deadline takes over the idle case a day after recording it.
    saved_at = oldest_verbatim_at(json.loads(list_form))
    assert saved_at is not None
    monkeypatch.setattr(
        "proactive_agent.history.time", SimpleNamespace(time=lambda: saved_at)
    )
    model_inputs = await imported_and_replayed(guild, list_form, listing=listing)
    stored = stored_history(guild)
    summary_input = await idle_summary_input(
        guild, saved_at + delay.total_seconds() + 1, expected
    )

    texts = [*model_inputs, stored, summary_input]
    if listing:
        assert_labels_current_and_every_message_kept(texts)
    else:
        saved_label = f"{OLAS_TITLE} (thread in #general)"
        for text in texts:
            assert contains(text, current_heading(saved_label))
        assert holds(stored, current_list_line(saved_label))
