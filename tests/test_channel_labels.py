"""Saved channel names are shown only while Discord shows they may be.

A thread's name is its owner's words. These cases run channel_labels on
saved texts directly, against a Discord stand-in that serves channels by
id, so each outcome (shown, replaced by the id, replaced by the unchecked
name) is pinned apart from a whole wake.
"""

from __future__ import annotations

import copy

import fakeredis.aioredis
import pytest
from selective_fixture import (
    CHANNEL,
    GUILD,
    KAI,
    MENTION,
    NIA,
    FakeDiscordServer,
    mention_envelope,
    privacy_list,
)

from proactive_agent.channel_labels import (
    UNCHECKED_CHANNEL_NAME,
    ChannelLabel,
    channel_label,
    channel_names_withheld,
    withhold_unshown_channel_names,
)
from proactive_agent.cleared_names import ClearedNames
from proactive_agent.discord import DiscordRESTError
from proactive_agent.notification_privacy import (
    check_notifications,
    render_checked_notifications,
)
from proactive_agent.optout_gate import (
    LEGACY_NOTIFICATION_WITHHELD,
    withhold_unchecked_notifications,
)
from proactive_agent.saved_text import UNRECOGNIZED_HEADER_KIND, saved_notifications

TITLE = "Help [Python]"
OTHER_GUILD = "777777777777777777"
NIAS_POST = {
    "id": CHANNEL,
    "name": TITLE,
    "type": 11,
    "guild_id": GUILD,
    "parent_id": "555555555555555555",
    "owner_id": NIA,
}
GENERAL = {"id": CHANNEL, "name": "general", "type": 0, "guild_id": GUILD}
LISTED = [{"id": "820000000000000001", "name": "random", "type": 0, "guild_id": GUILD}]
KAI_LINE = f"kai (username kai, id {KAI}) sent message id={MENTION}:"

# Every saved line that names a channel, with TITLE as the name, and the
# same line with the name replaced by the channel's id.
NAMING_LINES = {
    "bot header with id": (
        f"[#{TITLE}] [channel_id={CHANNEL}] [2026-10-03T12:00:00+00:00, mention] ",
        f"[#{CHANNEL}] [channel_id={CHANNEL}] [2026-10-03T12:00:00+00:00, mention] ",
    ),
    "worker header": (
        f"[#{TITLE}, channel_id={CHANNEL}] [12:00 UTC, mention] ",
        f"[#{CHANNEL}, channel_id={CHANNEL}] [12:00 UTC, mention] ",
    ),
    "watch instructions": (
        f"WATCH INSTRUCTIONS FOR #{TITLE} (channel_id={CHANNEL}):",
        f"WATCH INSTRUCTIONS FOR #{CHANNEL} (channel_id={CHANNEL}):",
    ),
    "channel": (
        f"- channel #{TITLE} (channel_id={CHANNEL})",
        f"- channel #{CHANNEL} (channel_id={CHANNEL})",
    ),
    "new post": (
        f"- new post: {TITLE} (channel_id={CHANNEL})",
        f"- new post: {CHANNEL} (channel_id={CHANNEL})",
    ),
    "switched-off post": (
        f"- switched off: the post {TITLE}; you no longer watch it or act "
        f"there (channel_id={CHANNEL})",
        f"- switched off: the post {CHANNEL}; you no longer watch it or act "
        f"there (channel_id={CHANNEL})",
    ),
    "channel details": (
        f"#{TITLE} (channel_id {CHANNEL}): a post in #help",
        f"#{CHANNEL} (channel_id {CHANNEL}): a post in #help",
    ),
    "forum post with its forum": (
        f"- post: {TITLE} (post in forum #help; tags: async) (channel_id={CHANNEL})",
        f"- post: {CHANNEL} (post in forum #help; tags: async) (channel_id={CHANNEL})",
    ),
    "switched-off thread with its channel": (
        f"- switched off: the post {TITLE} (thread in #general); you no longer "
        f"watch it or act there (channel_id={CHANNEL})",
        f"- switched off: the post {CHANNEL} (thread in #general); you no longer "
        f"watch it or act there (channel_id={CHANNEL})",
    ),
    "list_channels without a channel list": (
        f"- {CHANNEL} — #{TITLE}",
        f"- {CHANNEL} — #{CHANNEL}",
    ),
}


class ChannelsDiscord:
    """Discord serving channels by id and the guild's listed channels,
    recording each request; an id not served fails as Discord would."""

    def __init__(self, channels: dict[str, dict], listed=LISTED):
        self.channels = channels
        self.listed = listed
        self.requests: list[str] = []

    async def channel(self, channel_id: str) -> dict:
        self.requests.append(f"channel {channel_id}")
        if channel_id not in self.channels:
            raise DiscordRESTError(500, "unavailable")
        return self.channels[channel_id]

    async def guild_channels(self, guild_id: str) -> list[dict]:
        self.requests.append(f"guild {guild_id}")
        if self.listed is None:
            raise DiscordRESTError(500, "unavailable")
        return self.listed


def brief(*lines: str) -> list[dict]:
    return [
        {
            "kind": "request",
            "parts": [{"part_kind": "user-prompt", "content": "\n".join(lines)}],
        }
    ]


def tool_result(tool_name: str, *lines: str) -> list[dict]:
    return [
        {
            "kind": "request",
            "parts": [
                {
                    "part_kind": "tool-return",
                    "tool_name": tool_name,
                    "content": "\n".join(lines),
                }
            ],
        }
    ]


def cleared_names() -> ClearedNames:
    return ClearedNames(fakeredis.aioredis.FakeRedis(), GUILD)


def content(history: list[dict]) -> str:
    return history[0]["parts"][0]["content"]


async def withheld(history, discord, **listing) -> list[dict]:
    blocked, _ = await privacy_list(**listing)
    return await withhold_unshown_channel_names(
        history, discord, blocked, guild_id=GUILD, cleared=cleared_names()
    )


# -- reading a line's channel name -------------------------------------------


@pytest.mark.parametrize("line, _", NAMING_LINES.values(), ids=NAMING_LINES)
def test_each_naming_line_gives_the_name_and_id(line, _):
    label = channel_label(line)

    assert label is not None
    assert line[label.start : label.end] == TITLE
    assert label.channel_id == CHANNEL


def test_a_name_only_header_gives_the_name_without_an_id():
    line = f"[#{TITLE}] [2026-10-03T12:00:00+00:00, mention] "

    assert channel_label(line) == ChannelLabel(2, 2 + len(TITLE), TITLE, None)


DIGIT_TITLE = "123456789012345678"


@pytest.mark.parametrize(
    "label",
    [DIGIT_TITLE, f"general, channel_id={DIGIT_TITLE}", UNCHECKED_CHANNEL_NAME],
    ids=["all-digit-title", "worker-label", "unchecked-name"],
)
def test_a_headers_channel_id_field_names_the_channel_whatever_its_label(label):
    """The embedded bot's ``[channel_id=…]`` field names the channel, so the
    whole label before it is a name to check against that id, even when it
    is all digits or looks like another header's label."""
    line = f"[#{label}] [channel_id={CHANNEL}] [2026-10-03T12:00:00+00:00, mention] "

    assert channel_label(line) == ChannelLabel(2, 2 + len(label), label, CHANNEL)


@pytest.mark.parametrize(
    "line",
    [
        f"[#{CHANNEL}] [12:00 UTC, mention] ",
        f"[#{CHANNEL}] [channel_id={CHANNEL}] [2026-10-03T12:00:00+00:00, mention] ",
        f"[#{CHANNEL}, channel_id={CHANNEL}] [12:00 UTC, mention] ",
        f"[#{UNCHECKED_CHANNEL_NAME}] [12:00 UTC, mention] ",
        "[12:00 UTC, mode_change] ",
        f"> I asked about #{TITLE} (channel_id={CHANNEL})",
        KAI_LINE,
    ],
)
def test_a_line_showing_no_name_gives_none(line):
    assert channel_label(line) is None


# -- which names stay --------------------------------------------------------


@pytest.mark.parametrize("line, hidden", NAMING_LINES.values(), ids=NAMING_LINES)
async def test_a_selective_owners_title_becomes_the_id(line, hidden):
    discord = ChannelsDiscord({CHANNEL: NIAS_POST})
    history = brief(line, KAI_LINE)

    after = await withheld(history, discord, directed_only_user_ids=[NIA])

    assert content(after) == f"{hidden}\n{KAI_LINE}"


async def test_an_all_digit_title_beside_a_channel_id_field_becomes_the_id():
    discord = ChannelsDiscord({CHANNEL: {**NIAS_POST, "name": DIGIT_TITLE}})
    stamp = "[2026-10-03T12:00:00+00:00, mention] "
    history = brief(f"[#{DIGIT_TITLE}] [channel_id={CHANNEL}] {stamp}", KAI_LINE)

    after = await withheld(history, discord, directed_only_user_ids=[NIA])

    assert content(after) == f"[#{CHANNEL}] [channel_id={CHANNEL}] {stamp}\n{KAI_LINE}"


async def test_an_opted_out_owners_title_becomes_the_id():
    discord = ChannelsDiscord({CHANNEL: NIAS_POST})
    line, hidden = NAMING_LINES["worker header"]

    after = await withheld(brief(line), discord, user_ids=[NIA])

    assert content(after) == hidden


async def test_a_title_stays_while_its_owner_allows_everything():
    discord = ChannelsDiscord({CHANNEL: NIAS_POST})
    history = brief(*(line for line, _ in NAMING_LINES.values()))

    after = await withheld(history, discord, directed_only_user_ids=[KAI])

    assert after == history
    assert discord.requests == [f"channel {CHANNEL}"]


async def test_a_text_channels_name_stays():
    discord = ChannelsDiscord({CHANNEL: GENERAL})
    history = brief(f"[#general, channel_id={CHANNEL}] [12:00 UTC, mention] ")

    after = await withheld(history, discord, user_ids=[NIA])

    assert after == history


@pytest.mark.parametrize("line, hidden", NAMING_LINES.values(), ids=NAMING_LINES)
async def test_a_saved_name_the_channel_no_longer_has_becomes_the_id(line, hidden):
    """The saved text names the channel ``Help [Python]``; Discord says it
    is the text channel ``general``. The old name is no admin's word now,
    and may have been a member's title."""
    discord = ChannelsDiscord({CHANNEL: GENERAL})

    after = await withheld(brief(line), discord, directed_only_user_ids=[KAI])

    assert content(after) == hidden


@pytest.mark.parametrize(
    "channel",
    [
        {key: value for key, value in NIAS_POST.items() if key != "owner_id"},
        {**GENERAL, "guild_id": OTHER_GUILD},
    ],
    ids=["thread-without-owner", "other-guild"],
)
async def test_a_name_discord_does_not_vouch_for_becomes_the_id(channel):
    discord = ChannelsDiscord({CHANNEL: channel})
    line, hidden = NAMING_LINES["channel"]

    after = await withheld(brief(line), discord, directed_only_user_ids=[KAI])

    assert content(after) == hidden


async def test_a_name_discord_cannot_answer_for_becomes_the_id():
    discord = ChannelsDiscord({})
    line, hidden = NAMING_LINES["bot header with id"]

    after = await withheld(brief(line), discord, directed_only_user_ids=[KAI])

    assert content(after) == hidden


async def test_names_past_the_wakes_lookups_become_the_id():
    discord = ChannelsDiscord({CHANNEL: GENERAL})
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])
    line, hidden = NAMING_LINES["channel"]

    after = await withhold_unshown_channel_names(
        brief(line),
        discord,
        blocked,
        guild_id=GUILD,
        cleared=cleared_names(),
        max_lookups=0,
    )

    assert content(after) == hidden
    assert discord.requests == []


async def test_a_channel_read_this_wake_is_not_asked_again():
    discord = ChannelsDiscord({})
    blocked, _ = await privacy_list(directed_only_user_ids=[NIA])
    line, hidden = NAMING_LINES["channel"]

    after = await withhold_unshown_channel_names(
        brief(line),
        discord,
        blocked,
        guild_id=GUILD,
        cleared=cleared_names(),
        known_channels={CHANNEL: NIAS_POST},
    )

    assert content(after) == hidden
    assert discord.requests == []


async def test_each_channel_is_asked_once():
    discord = ChannelsDiscord({CHANNEL: NIAS_POST})
    lines = [line for line, _ in NAMING_LINES.values()]

    after = await withheld(brief(*lines), discord, directed_only_user_ids=[NIA])

    assert content(after) == "\n".join(hidden for _, hidden in NAMING_LINES.values())
    assert discord.requests == [f"channel {CHANNEL}"]


# -- a header naming its channel only by name --------------------------------


async def test_a_listed_channels_name_stays_without_an_id():
    discord = ChannelsDiscord({})
    history = brief("[#random] [2026-10-03T12:00:00+00:00, mention] ")

    after = await withheld(history, discord, directed_only_user_ids=[KAI])

    assert after == history
    assert discord.requests == [f"guild {GUILD}"]


@pytest.mark.parametrize("listed", [LISTED, None], ids=["unlisted", "listing-fails"])
async def test_an_unlisted_name_without_an_id_is_marked_unchecked(listed):
    discord = ChannelsDiscord({}, listed=listed)
    history = brief(f"[#{TITLE}] [2026-10-03T12:00:00+00:00, mention] ")

    after = await withheld(history, discord, directed_only_user_ids=[KAI])

    assert content(after) == (
        f"[#{UNCHECKED_CHANNEL_NAME}] [2026-10-03T12:00:00+00:00, mention] "
    )


async def test_a_listed_thread_does_not_vouch_for_its_title():
    discord = ChannelsDiscord({}, listed=[*LISTED, NIAS_POST])
    history = brief(f"[#{TITLE}] [2026-10-03T12:00:00+00:00, mention] ")

    after = await withheld(history, discord, directed_only_user_ids=[KAI])

    assert UNCHECKED_CHANNEL_NAME in content(after)


# -- what is touched ---------------------------------------------------------


@pytest.mark.parametrize("line, _", NAMING_LINES.values(), ids=NAMING_LINES)
async def test_without_rules_a_stale_name_stays_and_nothing_is_asked(line, _):
    discord = ChannelsDiscord({CHANNEL: GENERAL})

    after = await withheld(brief(line), discord)

    assert after == brief(line)
    assert discord.requests == []


async def test_without_rules_a_threads_current_title_stays():
    discord = ChannelsDiscord({CHANNEL: NIAS_POST})
    history = brief(NAMING_LINES["channel"][0])

    after = await withheld(history, discord)

    assert after == history


async def test_without_rules_an_unlisted_name_only_header_stays():
    discord = ChannelsDiscord({})
    history = brief(f"[#{TITLE}] [2026-10-03T12:00:00+00:00, mention] ")

    after = await withheld(history, discord)

    assert after == history
    assert discord.requests == []


async def test_without_a_loaded_list_nothing_is_asked_or_changed():
    discord = ChannelsDiscord({})
    history = brief(NAMING_LINES["channel"][0])

    after = await withhold_unshown_channel_names(
        history, discord, None, guild_id=GUILD, cleared=cleared_names()
    )

    assert after is history
    assert discord.requests == []


@pytest.mark.parametrize("tool_name", ["read_notifications", "list_channels"])
async def test_a_naming_tools_result_is_relabelled(tool_name):
    discord = ChannelsDiscord({CHANNEL: NIAS_POST})
    line, hidden = NAMING_LINES["worker header"]

    after = await withheld(
        tool_result(tool_name, line), discord, directed_only_user_ids=[NIA]
    )

    assert content(after) == hidden


async def test_another_tools_result_is_left_alone():
    discord = ChannelsDiscord({CHANNEL: NIAS_POST})
    history = tool_result("remember", NAMING_LINES["channel"][0])

    after = await withheld(history, discord, directed_only_user_ids=[NIA])

    assert after == history
    assert discord.requests == []


async def test_the_saved_history_is_not_mutated_and_keeps_its_line_count():
    discord = ChannelsDiscord({CHANNEL: NIAS_POST})
    history = brief(*(line for line, _ in NAMING_LINES.values()), KAI_LINE)
    saved = copy.deepcopy(history)

    after = await withheld(history, discord, directed_only_user_ids=[NIA])

    assert history == saved
    assert content(after).count("\n") == content(history).count("\n")
    assert TITLE not in content(after)


# -- readers that cannot ask Discord -----------------------------------------


async def test_a_reader_without_discord_gets_no_names_under_any_rule():
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])
    history = brief(f"[#general, channel_id={CHANNEL}] [12:00 UTC, mention] ")

    after = channel_names_withheld(history, blocked)

    assert content(after) == f"[#{CHANNEL}, channel_id={CHANNEL}] [12:00 UTC, mention] "


async def test_a_reader_without_discord_keeps_names_without_rules():
    blocked, _ = await privacy_list()
    history = brief(NAMING_LINES["channel"][0])

    assert channel_names_withheld(history, blocked) is history


# -- a queued notification ---------------------------------------------------


@pytest.mark.parametrize(
    "listing, prefix",
    [
        ({"directed_only_user_ids": [KAI, NIA]}, f"[#{CHANNEL}] [10:30 UTC, mention] "),
        (
            {"directed_only_user_ids": [KAI]},
            f"[#{TITLE}, channel_id={CHANNEL}] [10:30 UTC, mention] ",
        ),
    ],
    ids=["owner-selective", "owner-allows-all"],
)
async def test_a_queued_notification_names_a_hidden_title_by_id(listing, prefix):
    blocked, _ = await privacy_list(**listing)
    queued = mention_envelope().model_copy(update={"channel_name": TITLE})
    server = FakeDiscordServer()
    discord = server.client(blocked)
    await discord.identify()

    try:
        [checked] = await check_notifications(
            [queued],
            discord=discord,
            blocked_users=blocked,
            guild_id=GUILD,
            known_channels={CHANNEL: NIAS_POST},
        )
    finally:
        await discord.close()
    rendered = render_checked_notifications([checked]).text

    assert rendered.split("\n")[1].startswith(prefix)
    assert f"/api/v10/channels/{CHANNEL}" not in server.requests


# -- a header this parser does not read --------------------------------------

UNREADABLE = "[#general] [3 Oct 2026 12:00, mention] kai sent a message:"
OPENING = "NOTIFICATIONS since your last wake (oldest first):"


def test_an_unreadable_header_in_the_opening_starts_its_own_notification():
    text = f"{OPENING}\n{UNREADABLE}\n> kai aside"

    opening, unreadable = saved_notifications(text)

    assert opening.kind is None
    assert opening.lines == (OPENING,)
    assert unreadable.kind == UNRECOGNIZED_HEADER_KIND
    assert unreadable.lines == (UNREADABLE, "> kai aside")


def test_an_unreadable_header_as_the_first_line_starts_its_own_notification():
    [unreadable] = saved_notifications(f"{UNREADABLE}\n> kai aside")

    assert unreadable.kind == UNRECOGNIZED_HEADER_KIND


def test_an_unreadable_header_inside_a_notification_stays_part_of_it():
    header = f"[#general, channel_id={CHANNEL}] [12:00 UTC, mention] {KAI_LINE}"
    text = f"{OPENING}\n{header}\n{UNREADABLE}"

    notifications = saved_notifications(text)

    assert [item.kind for item in notifications] == [None, "mention"]


async def test_an_unreadable_header_is_withheld_under_a_rule():
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])
    text = f"{OPENING}\n{UNREADABLE}\n> kai aside"

    kept = withhold_unchecked_notifications(text, blocked)

    assert kept == f"{OPENING}\n{LEGACY_NOTIFICATION_WITHHELD}"
