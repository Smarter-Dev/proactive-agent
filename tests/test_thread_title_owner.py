"""A forum post's title follows its owner's choice, not the sender's.

The sample's channel is here a forum post titled ``Help [Python]`` that nia
started. Kai's mention and no-ping reply in it were saved under headers
naming the post: in the bot's brief, in a ``read_notifications`` result,
and in the worker's own brief of a queued notification. A ledger says those
messages are kai's and addressed to the bot; it says nothing of the title,
which is nia's. After a save, nia (and in some cases kai) changes their
choice: the title must leave the model input, the next save and a fresh
reload, while kai's permitted messages stay.
"""

from __future__ import annotations

import json

import pytest
from embedded_sample import (
    KAI,
    KAI_MENTION,
    KAI_NO_PING,
    MESSAGES,
    NIA,
    UNLEDGERED_VERSIONS,
    VERSIONS,
    WITHHELD,
    contains,
    discord_records,
    imported_and_replayed,
    nias_new_mention,
    sample_text,
    stored_history,
)
from notifications_only_sample import (
    FORUM_POST_TITLE,
    PLACEMENTS,
    kais_addressed_lines,
    notifications_only,
)
from selective_fixture import CHANNEL, GUILD, envelope
from worker_harness import Guild

from proactive_agent.contracts import NotificationEnvelope
from proactive_agent.keys import legacy_history_key

FORUM = "555555555555555555"
NIAS_POST = {
    "id": CHANNEL,
    "name": FORUM_POST_TITLE,
    "type": 11,
    "guild_id": GUILD,
    "parent_id": FORUM,
    "owner_id": NIA,
}
FORUM_CHANNEL = {"id": FORUM, "name": "help", "type": 15, "guild_id": GUILD}
CHANNEL_ID_LABEL = f"[#{CHANNEL}"

NOBODY_RESTRICTED: dict = {}
KAI_SELECTIVE = {"directed_only_user_ids": [KAI]}
# Before the save, then after it: kai keeps their choice, nia changes theirs.
SWITCHES = {
    "kai-selective/nia-selective": (
        KAI_SELECTIVE,
        {"directed_only_user_ids": [KAI, NIA]},
    ),
    "kai-selective/nia-blocked": (
        KAI_SELECTIVE,
        {"directed_only_user_ids": [KAI], "user_ids": [NIA]},
    ),
    "kai-allows-all/nia-selective": (
        NOBODY_RESTRICTED,
        {"directed_only_user_ids": [NIA]},
    ),
    "kai-allows-all/nia-blocked": (NOBODY_RESTRICTED, {"user_ids": [NIA]}),
}


def restricts_kai_to_addressed(listing: dict) -> bool:
    return KAI in listing.get("directed_only_user_ids", ())


def nias_post_guild() -> Guild:
    return Guild(discord_records(), channel=NIAS_POST, listed_channels=[FORUM_CHANNEL])


def saved_in_nias_post(sample_file: str, placement: str) -> str:
    """The notification-only history, every channel name in it the post's
    title, as the bot names a forum post: the mention's and reply's headers,
    the recovery's and summaries', and the watch-instructions heading."""
    return (
        notifications_only(sample_file, placement, {})
        .replace("[#general] ", f"[#{FORUM_POST_TITLE}] ")
        .replace("FOR #general (", f"FOR #{FORUM_POST_TITLE} (")
    )


def kais_queued(kind: str) -> NotificationEnvelope:
    """Kai's mention or no-ping reply, queued by the bot in nia's post."""
    if kind == "mention":
        message_id = KAI_MENTION
        body = (
            f"You were @mentioned by kai (username kai, id {KAI}) in message "
            f"id={KAI_MENTION} (sent_at=2026-10-03T12:00:13Z):\n"
            f"> {MESSAGES[KAI_MENTION]['content']}"
        )
    else:
        message_id = KAI_NO_PING
        body = (
            f"kai (username kai, id {KAI}) replied to your message "
            "id=1555912300953600011 (sent_at=2026-10-03T12:00:11Z, "
            '"the bot answers nia") with message '
            f"id={KAI_NO_PING} (sent_at=2026-10-03T12:00:14Z):\n"
            f"> {MESSAGES[KAI_NO_PING]['content']}"
        )
    return envelope(kind, body, (message_id,)).model_copy(
        update={"channel_name": FORUM_POST_TITLE}
    )


def assert_kai_kept_and_title_gone(
    text: str, kai_selective: bool, title: str = FORUM_POST_TITLE
) -> None:
    for line in kais_addressed_lines():
        assert contains(text, line), line
    assert not contains(text, title)
    assert contains(text, CHANNEL_ID_LABEL)
    if kai_selective:
        for line in WITHHELD:
            assert not contains(text, line), line


async def saved_then_switched(
    guild: Guild, before: dict, after: dict, *envelopes
) -> tuple[str, list[str], list[str]]:
    """One wake under ``before`` (saved), then ``after``: a wake by the
    same worker and one by a fresh worker that reloads the history. The
    first model input, then the later ones, and the history stored after
    each later wake."""
    await guild.set_list(**before)
    worker = await guild.worker()
    first = await worker.wake(*envelopes)
    await guild.set_list(**after)
    same_worker = await worker.wake(*envelopes)
    stored_after_switch = stored_history(guild)
    await worker.stop()
    reloaded = await guild.worker()
    after_reload = await reloaded.wake(*envelopes)
    await reloaded.stop()
    return (
        first,
        [same_worker, after_reload],
        [stored_after_switch, stored_history(guild)],
    )


@pytest.mark.parametrize("switch", SWITCHES, ids=SWITCHES)
@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("sample_file", VERSIONS.values(), ids=VERSIONS)
async def test_a_saved_title_leaves_once_its_owner_limits_access(
    sample_file, placement, switch
):
    before, after = SWITCHES[switch]
    guild = nias_post_guild()
    await guild.redis.set(
        legacy_history_key(GUILD), saved_in_nias_post(sample_file, placement)
    )

    _, model_inputs, stored = await saved_then_switched(
        guild, before, after, kais_queued("mention")
    )

    for text in (*model_inputs, *stored):
        assert_kai_kept_and_title_gone(
            text, kai_selective=restricts_kai_to_addressed(after)
        )


@pytest.mark.parametrize("switch", SWITCHES, ids=SWITCHES)
async def test_a_queued_title_leaves_the_workers_own_saved_brief(switch):
    """The worker saved its own brief of kai's queued mention and reply
    while nia allowed everything, under ``[#Help [Python], channel_id=…]``;
    nia then limits access."""
    before, after = SWITCHES[switch]
    guild = nias_post_guild()

    first, model_inputs, stored = await saved_then_switched(
        guild, before, after, kais_queued("mention"), kais_queued("reply_to_bot")
    )

    assert contains(first, f"[#{FORUM_POST_TITLE}, channel_id={CHANNEL}]")
    for text in (*model_inputs, *stored):
        assert_kai_kept_and_title_gone(
            text, kai_selective=restricts_kai_to_addressed(after)
        )


WATCH_HEADING = f"WATCH INSTRUCTIONS FOR #{FORUM_POST_TITLE} (channel_id={CHANNEL}):"
LISTED_TITLE = f"- channel #{FORUM_POST_TITLE} (channel_id={CHANNEL})"
WORKER_HEADER = f"[#{FORUM_POST_TITLE}, channel_id={CHANNEL}]"


def list_channels_results(model_input: str) -> list[str]:
    return [
        part["content"]
        for message in json.loads(model_input)
        for part in message["parts"]
        if part.get("tool_name") == "list_channels"
        and part.get("part_kind") == "tool-return"
    ]


async def whole_turns_saved_then_switched(
    guild: Guild, before: dict, after: dict
) -> tuple[str, list[str], list[str]]:
    """saved_then_switched, the model listing its channels in every wake."""
    await guild.set_list(**before)
    worker = await guild.worker()
    first = await worker.wake(kais_queued("mention"), list_channels=True)
    await guild.set_list(**after)
    same_worker = await worker.wake(kais_queued("mention"), list_channels=True)
    stored_after_switch = stored_history(guild)
    await worker.stop()
    reloaded = await guild.worker()
    after_reload = await reloaded.wake(kais_queued("mention"), list_channels=True)
    await reloaded.stop()
    return (
        first,
        [same_worker, after_reload],
        [stored_after_switch, stored_history(guild)],
    )


@pytest.mark.parametrize("switch", SWITCHES, ids=SWITCHES)
@pytest.mark.parametrize("sample_file", VERSIONS.values(), ids=VERSIONS)
async def test_a_whole_saved_turn_loses_the_title_once_its_owner_limits_access(
    sample_file, switch
):
    """The bot's saved brief names nia's post in its watch-instructions
    heading and in kai's notifications' headers. The worker then saves a
    whole turn while nia allows everything: its channel list, kai's queued
    mention under the post's title, and a list_channels result naming the
    post. Nia then changes their choice: no copy of the title may reach the
    model, the next save or a fresh reload, and kai's permitted lines stay."""
    before, after = SWITCHES[switch]
    guild = nias_post_guild()
    saved_by_the_bot = saved_in_nias_post(sample_file, "brief")
    assert contains(saved_by_the_bot, WATCH_HEADING)
    await guild.redis.set(legacy_history_key(GUILD), saved_by_the_bot)

    first, model_inputs, stored = await whole_turns_saved_then_switched(
        guild, before, after
    )

    for named in (LISTED_TITLE, WORKER_HEADER):
        assert contains(first, named), named
    assert any(FORUM_POST_TITLE in text for text in list_channels_results(first))
    for model_input in model_inputs:
        assert list_channels_results(model_input)
    for text in (*model_inputs, *stored):
        assert_kai_kept_and_title_gone(
            text, kai_selective=restricts_kai_to_addressed(after)
        )


async def test_a_saved_title_whose_owner_discord_does_not_give_leaves_under_a_rule():
    """Discord gives no owner for the post: once any member has a rule, its
    saved title cannot be shown to be its owner's to share."""
    post_without_owner = {
        key: value for key, value in NIAS_POST.items() if key != "owner_id"
    }
    guild = Guild(
        discord_records(),
        channel=post_without_owner,
        listed_channels=[FORUM_CHANNEL],
    )
    await guild.redis.set(
        legacy_history_key(GUILD),
        saved_in_nias_post(VERSIONS["with-ledgers"], "brief"),
    )

    first, model_inputs, stored = await whole_turns_saved_then_switched(
        guild, NOBODY_RESTRICTED, KAI_SELECTIVE
    )

    assert contains(first, WORKER_HEADER)
    for text in (*model_inputs, *stored):
        assert_kai_kept_and_title_gone(text, kai_selective=True)


@pytest.mark.parametrize("placement", PLACEMENTS)
async def test_the_title_stays_while_its_owner_allows_everything(placement):
    guild = nias_post_guild()

    model_inputs = await imported_and_replayed(
        guild,
        saved_in_nias_post(VERSIONS["with-ledgers"], placement),
        listing=KAI_SELECTIVE,
    )

    for text in (*model_inputs, stored_history(guild)):
        assert contains(text, f"[#{FORUM_POST_TITLE}] [channel_id={CHANNEL}]")
        for line in kais_addressed_lines():
            assert contains(text, line), line


DIGIT_TITLE = "123456789012345678"
GENERAL_LABEL = f"[#general] [channel_id={CHANNEL}]"
DIGIT_TITLE_LABEL = f"[#{DIGIT_TITLE}] [channel_id={CHANNEL}]"


def saved_under_a_digit_title(sample_file: str) -> str:
    """The sample, the labels of kai's mention and no-ping reply changed
    from ``#general`` to the post's all-digit title. Each line keeps its
    place, so a ledger that matched its text still does."""
    saved = sample_text(sample_file)
    assert saved.count(GENERAL_LABEL) == 2
    return saved.replace(GENERAL_LABEL, DIGIT_TITLE_LABEL)


@pytest.mark.parametrize("switch", SWITCHES, ids=SWITCHES)
@pytest.mark.parametrize("sample_file", VERSIONS.values(), ids=VERSIONS)
async def test_an_all_digit_title_leaves_once_its_owner_limits_access(
    sample_file, switch
):
    """Nia titled the post ``123456789012345678``. The header's
    ``[channel_id=…]`` field, not the label's look, says which channel it
    is, so the label is checked as nia's title. Without a ledger the worker
    rebuilds kai's notifications from Discord, naming the post as Discord
    does, so the first wake shows the title in that header instead."""
    before, after = SWITCHES[switch]
    guild = Guild(
        discord_records(),
        channel={**NIAS_POST, "name": DIGIT_TITLE},
        listed_channels=[FORUM_CHANNEL],
    )
    await guild.redis.set(
        legacy_history_key(GUILD), saved_under_a_digit_title(sample_file)
    )

    first, model_inputs, stored = await saved_then_switched(
        guild, before, after, nias_new_mention()
    )

    assert contains(first, DIGIT_TITLE)
    for text in (*model_inputs, *stored):
        assert_kai_kept_and_title_gone(
            text, kai_selective=restricts_kai_to_addressed(after), title=DIGIT_TITLE
        )
        if sample_file == VERSIONS["with-ledgers"]:
            assert contains(text, f"[#{CHANNEL}] [channel_id={CHANNEL}]")


# A header from a format this worker does not read (its stamp is neither
# ISO nor ``HH:MM UTC``), holding kai's private aside, saved before the
# first header it does read.
UNREADABLE_HEADER = (
    "[#general] [3 Oct 2026 12:00, mention] kai "
    f"(username kai, id {KAI}) sent message id=1555912300953600012 "
    "(sent_at=2026-10-03T12:00:12Z):\\n> kai aside about the private benchmark"
)
OPENING_END = "(approximate current time; delivery may be delayed)."


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize(
    "sample_file", UNLEDGERED_VERSIONS.values(), ids=UNLEDGERED_VERSIONS
)
async def test_an_unreadable_header_is_not_taken_for_the_briefs_own_text(
    sample_file, placement
):
    saved = notifications_only(sample_file, placement, {}).replace(
        f"{OPENING_END}\\n", f"{OPENING_END}\\n{UNREADABLE_HEADER}\\n"
    )
    assert "3 Oct 2026 12:00" in saved
    guild = Guild(discord_records())

    model_inputs = await imported_and_replayed(guild, saved)

    for text in (*model_inputs, stored_history(guild)):
        assert not contains(text, "kai aside about the private benchmark")
        for line in kais_addressed_lines():
            assert contains(text, line), line
