"""Every queued notification is checked against Discord before the model
reads it (smarter-dev #2).

Kai allows only messages addressed to the bot. A mention or a reply to the
bot reads when Discord confirms it; a watcher summary reads only when every
message it was written from is known and allowed; a restart recovery is
rebuilt from what Discord shows now. What cannot be checked is withheld,
and what was read carries its facts so a later read decides again.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
from selective_fixture import (
    ASIDE,
    ASIDE_FILE,
    ASIDE_SUMMARY_TEXT,
    ASIDE_TEXT,
    BOT,
    BOT_ANSWER,
    CHANNEL,
    FOLLOW_UP,
    GUILD,
    HIDDEN_TEXTS,
    KAI,
    MENTION,
    MENTION_TEXT,
    NIA,
    NIA_QUESTION,
    NIA_TEXT,
    NO_PING_REPLY,
    NO_PING_TEXT,
    RECOVERED_IDS,
    RECOVERY_NAMING_NIA,
    REPLY_TO_NIA,
    SUMMARY_TEXT,
    FakeDiscordServer,
    discord_records,
    envelope,
    mention_envelope,
    no_ping_envelope,
    privacy_list,
    summary_envelope,
    switch_list,
)

from proactive_agent.message_privacy import MessageFacts
from proactive_agent.notification_privacy import (
    WITHHELD_SUMMARY,
    CheckedNotification,
    check_notifications,
    render_checked_notifications,
)
from proactive_agent.optout_gate import filter_ledgered_text
from proactive_agent.transcript import BLOCKED_LINE

ALL_MESSAGES = (
    ASIDE,
    MENTION,
    BOT_ANSWER,
    NO_PING_REPLY,
    NIA_QUESTION,
    REPLY_TO_NIA,
    FOLLOW_UP,
)


class FailingDiscordServer(FakeDiscordServer):
    """Discord answering 500 for the given message ids."""

    def __init__(self, failing_ids: set[str], records=None):
        super().__init__(records)
        self.failing_ids = failing_ids

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.rsplit("/", 1)[1] in self.failing_ids:
            self.requests.append(request.url.path)
            return httpx.Response(500, json={"code": 0})
        if request.url.path.endswith("/messages"):
            # The window read fails too, so each source is asked alone.
            self.requests.append(request.url.path)
            return httpx.Response(500, json={"code": 0})
        return super().handler(request)


async def check(
    blocked,
    notifications,
    *,
    server: FakeDiscordServer | None = None,
    max_lookups: int = 100,
) -> tuple[list[CheckedNotification], FakeDiscordServer]:
    server = server or FakeDiscordServer()
    discord = server.client(blocked)
    await discord.identify()
    try:
        checked = await check_notifications(
            notifications,
            discord=discord,
            blocked_users=blocked,
            guild_id=GUILD,
            max_lookups=max_lookups,
        )
    finally:
        await discord.close()
    return checked, server


def kai_selective():
    return privacy_list(directed_only_user_ids=[KAI])


# -- mentions and replies to the bot -----------------------------------------


async def test_a_confirmed_mention_reads_with_its_facts():
    blocked, _ = await kai_selective()

    [checked], _ = await check(blocked, [mention_envelope()])

    assert MENTION_TEXT in checked.body.text
    assert [segment.messages for segment in checked.body.segments] == [
        (MessageFacts(MENTION, KAI, True),)
    ]


async def test_a_confirmed_no_ping_reply_reads():
    blocked, _ = await kai_selective()

    [checked], _ = await check(blocked, [no_ping_envelope()])

    assert NO_PING_TEXT in checked.body.text
    assert checked.body.message_ids() == {NO_PING_REPLY}


async def test_a_mention_discord_does_not_confirm_is_dropped():
    blocked, _ = await kai_selective()
    forged = envelope("mention", f"You were @mentioned: {ASIDE_TEXT}", (ASIDE,))

    checked, _ = await check(blocked, [forged])

    assert checked == []


async def test_a_mention_of_a_deleted_message_is_dropped():
    blocked, _ = await kai_selective()
    records = discord_records()
    del records[MENTION]

    checked, _ = await check(
        blocked, [mention_envelope()], server=FakeDiscordServer(records)
    )

    assert checked == []


async def test_a_fully_blocked_members_mention_is_dropped():
    blocked, _ = await privacy_list(user_ids=[KAI])

    checked, _ = await check(blocked, [mention_envelope()])

    assert checked == []


async def test_a_mention_discord_cannot_answer_for_is_dropped_under_a_rule():
    blocked, _ = await kai_selective()

    checked, _ = await check(
        blocked, [mention_envelope()], server=FailingDiscordServer({MENTION})
    )

    assert checked == []


async def test_a_mention_discord_cannot_answer_for_reads_unverified_without_rules():
    blocked, api = await privacy_list()

    [checked], _ = await check(
        blocked, [mention_envelope()], server=FailingDiscordServer({MENTION})
    )

    assert MENTION_TEXT in checked.body.text
    await switch_list(blocked, api, directed_only_user_ids=[KAI])
    later = filter_ledgered_text(checked.body.text, checked.body.segments, blocked)
    assert later.text == BLOCKED_LINE


# -- watcher summaries --------------------------------------------------------


async def test_a_summary_without_sources_is_withheld():
    blocked, _ = await kai_selective()

    [checked], _ = await check(blocked, [summary_envelope((MENTION,), ())])

    assert checked.body.text == WITHHELD_SUMMARY
    assert checked.body.message_ids() == set()


async def test_a_fully_verified_summary_reads_with_one_window_read():
    blocked, _ = await kai_selective()
    sources = (MENTION, BOT_ANSWER, NIA_QUESTION)

    [checked], server = await check(blocked, [summary_envelope((MENTION,), sources)])

    assert SUMMARY_TEXT in checked.body.text
    assert checked.body.message_ids() == set(sources)
    assert server.requests.count(f"/api/v10/channels/{CHANNEL}/messages") == 1
    assert not any(path.endswith(f"/messages/{MENTION}") for path in server.requests)


async def test_a_summary_whose_context_holds_a_hidden_message_is_withheld():
    """Its relevant message is allowed; one it was written from is not."""
    blocked, _ = await kai_selective()
    stale = summary_envelope(
        (MENTION,), (ASIDE, MENTION, BOT_ANSWER), text=ASIDE_SUMMARY_TEXT
    )

    [checked], _ = await check(blocked, [stale])

    assert checked.body.text == WITHHELD_SUMMARY


async def test_a_summary_whose_sources_miss_a_relevant_id_is_withheld():
    blocked, _ = await kai_selective()

    [checked], _ = await check(
        blocked, [summary_envelope((MENTION, NIA_QUESTION), (MENTION,))]
    )

    assert checked.body.text == WITHHELD_SUMMARY


async def test_a_summary_with_a_deleted_source_is_withheld():
    blocked, _ = await kai_selective()
    records = discord_records()
    del records[NIA_QUESTION]

    [checked], _ = await check(
        blocked,
        [summary_envelope((MENTION,), (MENTION, NIA_QUESTION))],
        server=FakeDiscordServer(records),
    )

    assert checked.body.text == WITHHELD_SUMMARY


async def test_a_summary_with_a_selective_source_edited_after_it_is_withheld():
    """The summary saw the text before the edit; whether that text was
    addressed to the bot cannot be known."""
    blocked, _ = await kai_selective()
    records = discord_records()
    records[MENTION] = {
        **records[MENTION],
        "edited_timestamp": "2026-12-18T11:00:00.000000+00:00",
    }

    [checked], _ = await check(
        blocked,
        [summary_envelope((MENTION,), (MENTION,))],
        server=FakeDiscordServer(records),
    )

    assert checked.body.text == WITHHELD_SUMMARY


async def test_an_edit_by_a_member_without_rules_keeps_the_summary():
    blocked, _ = await kai_selective()
    records = discord_records()
    records[NIA_QUESTION] = {
        **records[NIA_QUESTION],
        "edited_timestamp": "2026-12-18T11:00:00.000000+00:00",
    }

    [checked], _ = await check(
        blocked,
        [summary_envelope((NIA_QUESTION,), (NIA_QUESTION,))],
        server=FakeDiscordServer(records),
    )

    assert SUMMARY_TEXT in checked.body.text


async def test_a_summary_discord_cannot_answer_for_is_withheld():
    blocked, _ = await kai_selective()

    [checked], _ = await check(
        blocked,
        [summary_envelope((MENTION,), (MENTION,))],
        server=FailingDiscordServer({MENTION}),
    )

    assert checked.body.text == WITHHELD_SUMMARY


async def test_a_summary_needing_more_lookups_than_are_left_is_withheld():
    blocked, _ = await kai_selective()

    [checked], server = await check(
        blocked, [summary_envelope((MENTION,), (MENTION,))], max_lookups=0
    )

    assert checked.body.text == WITHHELD_SUMMARY
    # Only the channel itself is read, for its name (channel_labels).
    assert [path for path in server.requests if "/channels/" in path] == [
        f"/api/v10/channels/{CHANNEL}"
    ]


async def test_an_unsourced_summary_reads_until_a_rule_applies():
    """With nobody restricted it reads unverified; the next read under a
    rule withholds it."""
    blocked, api = await privacy_list()

    [checked], server = await check(blocked, [summary_envelope((MENTION,), ())])

    assert SUMMARY_TEXT in checked.body.text
    assert not any("/channels/" in path for path in server.requests)
    await switch_list(blocked, api, directed_only_user_ids=[KAI])
    later = filter_ledgered_text(checked.body.text, checked.body.segments, blocked)
    assert SUMMARY_TEXT not in later.text


async def test_a_verified_summary_is_withheld_once_a_source_becomes_hidden():
    blocked, api = await privacy_list()
    summary = summary_envelope((NIA_QUESTION,), (ASIDE, NIA_QUESTION))

    [checked], _ = await check(blocked, [summary])

    assert SUMMARY_TEXT in checked.body.text
    await switch_list(blocked, api, directed_only_user_ids=[KAI])
    later = filter_ledgered_text(checked.body.text, checked.body.segments, blocked)
    assert later.text == BLOCKED_LINE


# -- forum openers --------------------------------------------------------------


def forum_opener(message_id: str, content: str):
    body = (
        "New forum post, sent straight to you: this forum skips the watcher "
        f"for new posts. kai_rs (username kai_rs, id {KAI}) opened it with "
        f"message id={message_id} (sent_at=2026-12-18T10:01:00Z):\n> {content}"
    )
    return envelope("watcher_summary", body, (message_id,), sources=(message_id,))


async def test_an_ordinary_forum_opener_from_a_selective_member_is_withheld():
    blocked, _ = await kai_selective()

    [checked], _ = await check(
        blocked, [forum_opener(ASIDE, f"{ASIDE_TEXT} [attachment: {ASIDE_FILE}]")]
    )

    assert checked.body.text == WITHHELD_SUMMARY


async def test_a_forum_opener_mentioning_the_bot_reads():
    blocked, _ = await kai_selective()

    [checked], _ = await check(blocked, [forum_opener(MENTION, MENTION_TEXT)])

    assert MENTION_TEXT in checked.body.text
    assert checked.body.segments[0].messages == (MessageFacts(MENTION, KAI, True),)


async def test_a_mention_reads_while_a_summary_in_its_channel_is_withheld():
    """A mention needs no source list; a summary beside it does."""
    blocked, _ = await kai_selective()

    checked, _ = await check(
        blocked,
        [
            summary_envelope((MENTION,), (), text=ASIDE_SUMMARY_TEXT),
            mention_envelope(),
            no_ping_envelope(),
        ],
    )

    brief = render_checked_notifications(checked, 0).text
    assert MENTION_TEXT in brief
    assert NO_PING_TEXT in brief
    assert WITHHELD_SUMMARY in brief
    assert ASIDE_SUMMARY_TEXT not in brief


# -- restart recovery, reactions, other kinds ---------------------------------


async def test_a_recovery_is_rebuilt_from_what_discord_shows():
    blocked, _ = await kai_selective()
    bot_text = "\n".join(
        [
            "The bot restarted; 7 messages arrived while it was down:",
            f"- kai_rs (username kai_rs, id {KAI}) sent message id={ASIDE} "
            f"(sent_at=2026-12-18T10:01:00Z):\n  > {ASIDE_TEXT} "
            f"[attachment: {ASIDE_FILE}]",
        ]
    )
    recovery = envelope("recovery", bot_text, ALL_MESSAGES, wakes=False)

    [checked], _ = await check(blocked, [recovery])

    text = checked.body.text
    assert MENTION_TEXT in text
    assert NO_PING_TEXT in text
    for hidden in HIDDEN_TEXTS:
        assert hidden not in text
    assert checked.body.message_ids() == {
        MENTION,
        BOT_ANSWER,
        NO_PING_REPLY,
        NIA_QUESTION,
    }


async def test_a_recovery_naming_a_newly_blocked_member_keeps_the_others():
    """Queued before nia opted out: nia's message goes, kai's allowed ones
    stay."""
    blocked, _ = await privacy_list(user_ids=[NIA], directed_only_user_ids=[KAI])
    recovery = envelope("recovery", RECOVERY_NAMING_NIA, RECOVERED_IDS, wakes=False)

    [checked], _ = await check(blocked, [recovery])

    text = checked.body.text
    assert MENTION_TEXT in text
    assert NO_PING_TEXT in text
    for hidden in (*HIDDEN_TEXTS, NIA_TEXT, NIA):
        assert hidden not in text
    assert checked.body.message_ids() == {MENTION, NO_PING_REPLY}


async def test_a_recovery_with_nothing_left_to_show_is_dropped():
    blocked, _ = await kai_selective()
    recovery = envelope("recovery", "restarted", (ASIDE, FOLLOW_UP), wakes=False)

    checked, _ = await check(blocked, [recovery])

    assert checked == []


def reaction(reactor: str, created_at: datetime):
    body = (
        f"someone (id {reactor}) reacted 👍 to your message {BOT_ANSWER}. A "
        "reaction is a LOW signal."
    )
    return envelope("reaction", body, (BOT_ANSWER,), created_at=created_at)


async def test_a_selective_members_reaction_is_dropped():
    blocked, _ = await kai_selective()

    checked, _ = await check(blocked, [reaction(KAI, datetime.now(UTC))])

    assert checked == []


async def test_a_reaction_from_a_member_without_rules_reads():
    blocked, _ = await kai_selective()

    [checked], _ = await check(blocked, [reaction(NIA, datetime.now(UTC))])

    assert "reacted" in checked.body.text
    [facts] = checked.body.segments[0].messages
    assert facts.author_id == NIA
    assert facts.addressed is False


async def test_a_mode_change_reads_as_written():
    blocked, _ = await kai_selective()
    change = envelope("mode_change", "Monitoring mode changed to active.")

    [checked], server = await check(blocked, [change])

    assert checked.body.text == "Monitoring mode changed to active."
    # Only the channel itself is read, for its name (channel_labels).
    assert [path for path in server.requests if "/channels/" in path] == [
        f"/api/v10/channels/{CHANNEL}"
    ]


async def test_the_rendered_brief_ledger_matches_its_text():
    blocked, _ = await kai_selective()
    checked, _ = await check(
        blocked,
        [mention_envelope(), summary_envelope((MENTION,), ()), no_ping_envelope()],
    )

    brief = render_checked_notifications(checked, 2)

    assert sum(segment.lines for segment in brief.segments) == (
        brief.text.count("\n") + 1
    )
    assert "(2 older notifications were dropped)" in brief.text
    kept = filter_ledgered_text(brief.text, brief.segments, blocked)
    assert kept.text == brief.text


async def test_the_bot_id_is_the_workers_own():
    blocked, _ = await kai_selective()
    server = FakeDiscordServer()
    discord = server.client(blocked)
    await discord.identify()
    await discord.close()

    assert discord.bot_user_id == BOT
