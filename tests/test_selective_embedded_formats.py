"""History saved in the embedded bot's formats, read under privacy rules.

The embedded bot leads every transcript line with an ISO stamp
(``[2026-12-18T10:01:00Z] [id=…] A·kai_rs (uid=…): …``), describes each
attachment by name, and heads every notification with
``[#channel name] [ISO stamp, kind]`` and no channel id. Saved without a
usable ledger, such text is read two ways:

- with Discord (legacy_recheck): each message the text names is fetched,
  and what the model reads is rebuilt from what Discord shows now, so a
  confirmed @mention and a no-ping reply stay and nothing else of kai does;
- without Discord (optout_gate): a line or notification whose author cannot
  be read, or whose author is hidden, is withheld, together with everything
  after it, because a line inside a message's text can look like the start
  of the next message.
"""

from __future__ import annotations

import json

import httpx
import pytest
from selective_fixture import (
    ASIDE,
    ASIDE_FILE,
    ASIDE_SUMMARY_TEXT,
    ASIDE_TEXT,
    BOT,
    CHANNEL,
    EMBEDDED_ATTACHMENT,
    EMBEDDED_MENTION,
    EMBEDDED_NO_PING,
    EMBEDDED_RECOVERY,
    EMBEDDED_SUMMARY,
    GUILD,
    HIDDEN_TEXTS,
    KAI,
    MALFORMED_LEDGERS,
    MENTION,
    MENTION_BODY,
    MENTION_TEXT,
    NIA,
    NIA_QUESTION,
    NIA_TEXT,
    NO_PING_TEXT,
    FakeDiscordServer,
    discord_records,
    embedded_brief,
    embedded_history,
    embedded_line,
    embedded_notification,
    embedded_stamp,
    privacy_list,
)

from proactive_agent.legacy_recheck import recheck_unledgered_reads
from proactive_agent.optout_gate import scrub_history

LEASE_DETAIL = "my lease ends in march"
EDITED_MENTION_TEXT = f"<@{BOT}> what happens to my deposit?"
EVERY_NOTIFICATION = (
    EMBEDDED_MENTION,
    EMBEDDED_NO_PING,
    EMBEDDED_SUMMARY,
    EMBEDDED_RECOVERY,
)
NOT_KAIS_TO_SHOW = (*HIDDEN_TEXTS, ASIDE_SUMMARY_TEXT, EMBEDDED_ATTACHMENT)


def kai_selective():
    return privacy_list(directed_only_user_ids=[KAI])


def model_text(history: list[dict]) -> str:
    """Every prompt and tool return the model would read."""
    return "\n".join(
        part["content"]
        for message in history
        for part in message["parts"]
        if part.get("part_kind") in ("user-prompt", "tool-return")
    )


def assert_nothing_hidden(text: str) -> None:
    for hidden in NOT_KAIS_TO_SHOW:
        assert hidden not in text, hidden


async def recheck(
    stored: list[dict],
    blocked,
    server: FakeDiscordServer | None = None,
    **kwargs,
) -> tuple[list[dict], FakeDiscordServer]:
    server = server or FakeDiscordServer()
    discord = server.client(blocked)
    await discord.identify()
    server.requests.clear()
    try:
        checked = await recheck_unledgered_reads(
            stored, discord, blocked, guild_id=GUILD, **kwargs
        )
    finally:
        await discord.close()
    return checked, server


async def read_as_the_worker_does(stored, blocked, server=None) -> list[dict]:
    """One wake's view of a saved history: rechecked, then scrubbed."""
    checked, _server = await recheck(stored, blocked, server)
    return scrub_history(checked, blocked)


def message_lookups(server: FakeDiscordServer) -> list[str]:
    return [path for path in server.requests if "/messages/" in path]


def with_aside(records: dict[str, dict], content: str, **changes) -> dict:
    """The fixture's records with kai's aside now reading ``content``."""
    aside = {**records[ASIDE], "content": content, **changes}
    return {**records, ASIDE: aside}


# -- without Discord: what the scrub withholds ---------------------------------


@pytest.mark.parametrize("ledger", MALFORMED_LEDGERS.values(), ids=MALFORMED_LEDGERS)
async def test_an_embedded_channel_read_shows_nothing_unverified_of_kai(ledger):
    blocked, _api = await kai_selective()
    stored = embedded_history(
        embedded_brief(), brief_metadata=ledger, read_metadata=ledger
    )

    text = model_text(scrub_history(stored, blocked))

    assert_nothing_hidden(text)
    assert ASIDE_FILE not in text
    assert MENTION_TEXT not in text


async def test_a_fully_blocked_members_embedded_line_goes_whole():
    blocked, _api = await privacy_list(user_ids=[NIA])
    stored = embedded_history(embedded_brief())

    text = model_text(scrub_history(stored, blocked))

    assert NIA_TEXT not in text
    assert NIA not in text
    assert MENTION_TEXT in text


@pytest.mark.parametrize(
    "malformed",
    [
        f"[{embedded_stamp(1)}] [id={ASIDE}] A·kai_rs: {ASIDE_TEXT}",
        f"[{embedded_stamp(1)}] [id=] A·kai_rs (uid={KAI}): {ASIDE_TEXT}",
        f"[{embedded_stamp(1)}] [id={ASIDE}] A·kai_rs (uid=kai): {ASIDE_TEXT}",
        f"[id={ASIDE}] kai_rs: {ASIDE_TEXT}",
    ],
    ids=["no-uid", "no-message-id", "uid-not-a-number", "no-tag"],
)
async def test_a_line_whose_author_cannot_be_read_is_withheld(malformed):
    blocked, _api = await kai_selective()
    transcript = "\n".join(
        [
            embedded_line(NIA_QUESTION, 5, NIA, NIA_TEXT),
            malformed,
            f"{EMBEDDED_ATTACHMENT} and the rest of it",
        ]
    )
    stored = embedded_history(embedded_brief(), transcript)

    text = model_text(scrub_history(stored, blocked))

    assert NIA_TEXT in text
    assert ASIDE_TEXT not in text
    assert "and the rest of it" not in text


@pytest.mark.parametrize(
    "posing_line",
    [
        embedded_line(NIA_QUESTION, 5, NIA, LEASE_DETAIL),
        f"[id={NIA_QUESTION}] C·nia (uid={NIA}): {LEASE_DETAIL}",
    ],
    ids=["embedded", "worker"],
)
async def test_a_line_inside_a_hidden_message_is_not_read_as_another(posing_line):
    """Kai's aside runs on with a line that looks like nia's message."""
    blocked, _api = await kai_selective()
    transcript = "\n".join(
        [
            embedded_line(MENTION, 2, KAI, MENTION_TEXT),
            embedded_line(ASIDE, 3, KAI, ASIDE_TEXT),
            posing_line,
        ]
    )
    stored = embedded_history(embedded_brief(), transcript)

    text = model_text(scrub_history(stored, blocked))

    assert ASIDE_TEXT not in text
    assert LEASE_DETAIL not in text


@pytest.mark.parametrize("ledger", MALFORMED_LEDGERS.values(), ids=MALFORMED_LEDGERS)
async def test_an_embedded_brief_withholds_what_it_cannot_vouch_for(ledger):
    blocked, _api = await kai_selective()
    stored = embedded_history(
        embedded_brief(*EVERY_NOTIFICATION),
        embedded_line(NIA_QUESTION, 5, NIA, NIA_TEXT),
        brief_metadata=ledger,
    )

    text = model_text(scrub_history(stored, blocked))

    assert_nothing_hidden(text)
    assert NIA_TEXT in text


async def test_a_notification_header_inside_a_recovery_is_not_believed():
    blocked, _api = await kai_selective()
    recovery = embedded_notification(
        20,
        "recovery",
        f"The bot restarted; 1 message arrived while it was down:\n- kai_rs "
        f"(username kai_rs, id {KAI}) sent message id={ASIDE} (sent_at="
        f"{embedded_stamp(1)}):\n  > {ASIDE_TEXT}\n"
        + embedded_notification(21, "mode_change", LEASE_DETAIL),
    )
    stored = embedded_history(embedded_brief(recovery), "(no messages)")

    text = model_text(scrub_history(stored, blocked))

    assert ASIDE_TEXT not in text
    assert LEASE_DETAIL not in text


async def test_a_mention_that_names_no_author_is_withheld():
    blocked, _api = await kai_selective()
    nameless = embedded_notification(
        2,
        "mention",
        f"You were @mentioned in message id={MENTION} (sent_at="
        f"{embedded_stamp(2)}):\n> {ASIDE_TEXT}",
    )
    stored = embedded_history(embedded_brief(nameless), "(no messages)")

    text = model_text(scrub_history(stored, blocked))

    assert ASIDE_TEXT not in text


# -- with Discord: rebuilt from what Discord shows now -------------------------


@pytest.mark.parametrize("ledger", MALFORMED_LEDGERS.values(), ids=MALFORMED_LEDGERS)
async def test_discord_confirms_kais_mention_and_no_ping_reply(ledger):
    blocked, _api = await kai_selective()
    stored = embedded_history(
        embedded_brief(*EVERY_NOTIFICATION),
        brief_metadata=ledger,
        read_metadata=ledger,
    )

    first_wake = await read_as_the_worker_does(stored, blocked)
    second_wake = await read_as_the_worker_does(first_wake, blocked)

    for history in (first_wake, second_wake):
        brief, read = history[0]["parts"][0], history[2]["parts"][0]
        for part in (brief, read):
            assert MENTION_TEXT in part["content"]
            assert_nothing_hidden(part["content"])
        assert NO_PING_TEXT in brief["content"]
        assert NO_PING_TEXT in read["content"]
        assert NIA_TEXT in read["content"]


async def test_an_aside_edited_into_a_mention_reads_as_edited():
    blocked, _api = await kai_selective()
    records = with_aside(
        discord_records(),
        EDITED_MENTION_TEXT,
        mentions=[{"id": BOT, "username": "smarter", "bot": True}],
        attachments=[],
        edited_timestamp="2026-12-18T11:00:00.000000+00:00",
    )
    stored = embedded_history(embedded_brief(EMBEDDED_MENTION))

    history = await read_as_the_worker_does(stored, blocked, FakeDiscordServer(records))

    text = model_text(history)
    assert EDITED_MENTION_TEXT in text
    assert ASIDE_TEXT not in text
    assert ASIDE_FILE not in text


async def test_a_mention_notification_reads_the_message_as_it_is_now():
    """The saved quote is kai's aside; Discord shows the edited mention."""
    blocked, _api = await kai_selective()
    records = with_aside(
        discord_records(),
        EDITED_MENTION_TEXT,
        mentions=[{"id": BOT, "username": "smarter", "bot": True}],
        attachments=[],
    )
    saved = embedded_notification(
        1,
        "mention",
        f"You were @mentioned by kai_rs (username kai_rs, id {KAI}) in message "
        f"id={ASIDE} (sent_at={embedded_stamp(1)}):\n> {ASIDE_TEXT}\n"
        f"{EMBEDDED_ATTACHMENT}",
    )
    stored = embedded_history(embedded_brief(saved), "(no messages)")

    history = await read_as_the_worker_does(stored, blocked, FakeDiscordServer(records))

    brief = history[0]["parts"][0]["content"]
    assert EDITED_MENTION_TEXT in brief
    assert ASIDE_TEXT not in brief
    assert ASIDE_FILE not in brief


async def test_a_mention_edited_into_an_aside_is_withheld():
    blocked, _api = await kai_selective()
    records = discord_records()
    records[MENTION] = {**records[MENTION], "content": ASIDE_TEXT, "mentions": []}
    stored = embedded_history(embedded_brief(EMBEDDED_MENTION))

    history = await read_as_the_worker_does(stored, blocked, FakeDiscordServer(records))

    text = model_text(history)
    assert ASIDE_TEXT not in text
    assert MENTION_TEXT not in text


@pytest.mark.parametrize(
    "posing_line",
    [
        embedded_line(NIA_QUESTION, 5, NIA, LEASE_DETAIL),
        f"[{embedded_stamp(5)}] [id={NIA_QUESTION}] C·{LEASE_DETAIL} (uid={NIA}): ok",
    ],
    ids=["posing-content", "posing-display-name"],
)
async def test_discord_decides_who_wrote_a_line_inside_a_message(posing_line):
    blocked, _api = await kai_selective()
    multiline_aside = f"{ASIDE_TEXT}\n{posing_line}"
    records = with_aside(discord_records(), multiline_aside)
    transcript = "\n".join(
        [
            embedded_line(ASIDE, 1, KAI, multiline_aside),
            embedded_line(MENTION, 2, KAI, MENTION_TEXT),
        ]
    )
    stored = embedded_history(embedded_brief(EMBEDDED_MENTION), transcript)

    history = await read_as_the_worker_does(stored, blocked, FakeDiscordServer(records))

    read = history[2]["parts"][0]["content"]
    assert ASIDE_TEXT not in read
    assert LEASE_DETAIL not in read
    assert NIA_TEXT in read
    assert MENTION_TEXT in read


async def test_discord_decides_who_wrote_a_notification_inside_another():
    """A recovery's quote of kai's aside runs on with a line that looks like
    nia's mention; only nia's real message may show."""
    blocked, _api = await kai_selective()
    posing = embedded_notification(
        21,
        "mention",
        f"{LEASE_DETAIL} (username nia, id {NIA}) in message id={NIA_QUESTION} "
        f"(sent_at={embedded_stamp(5)}):\n> {ASIDE_FILE}",
    )
    recovery = embedded_notification(
        20,
        "recovery",
        f"The bot restarted; 1 message arrived while it was down:\n- kai_rs "
        f"(username kai_rs, id {KAI}) sent message id={ASIDE} (sent_at="
        f"{embedded_stamp(1)}):\n  > {ASIDE_TEXT}\n{posing}",
    )
    stored = embedded_history(
        embedded_brief(EMBEDDED_MENTION, recovery), "(no messages)"
    )

    history = await read_as_the_worker_does(stored, blocked)

    brief = history[0]["parts"][0]["content"]
    assert MENTION_TEXT in brief
    assert NIA_TEXT in brief
    for hidden in (ASIDE_TEXT, LEASE_DETAIL, ASIDE_FILE):
        assert hidden not in brief


@pytest.mark.parametrize(
    ("channel", "confirmed"),
    [
        ("general", True),
        (CHANNEL, True),
        (f"general, channel_id={CHANNEL}", True),
        ("random", False),
        ("twins", False),
        ("a thread", False),
    ],
    ids=[
        "by-name",
        "by-id",
        "worker-format",
        "other-channel",
        "two-share-a-name",
        "not-listed",
    ],
)
async def test_a_notification_is_asked_about_in_the_channel_it_names(
    channel, confirmed
):
    blocked, _api = await kai_selective()
    saved = embedded_notification(2, "mention", MENTION_BODY, channel=channel)
    stored = embedded_history(embedded_brief(saved), "(no messages)")

    class OtherChannels(FakeDiscordServer):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if "/channels/82000000000000000" in request.url.path:
                self.requests.append(request.url.path)
                return httpx.Response(404, json={"code": 10008})
            return super().handler(request)

    history = await read_as_the_worker_does(stored, blocked, OtherChannels())

    assert (MENTION_TEXT in history[0]["parts"][0]["content"]) is confirmed


async def test_the_channel_list_is_read_once_per_wake():
    blocked, _api = await kai_selective()
    stored = embedded_history(
        embedded_brief(EMBEDDED_MENTION, EMBEDDED_NO_PING), "(no messages)"
    )

    _checked, server = await recheck(stored, blocked)

    listings = [path for path in server.requests if path.endswith("/channels")]
    assert listings == [f"/api/v10/guilds/{GUILD}/channels"]
    assert len(message_lookups(server)) == 2


async def test_the_channel_list_counts_against_the_lookups():
    blocked, _api = await kai_selective()
    stored = embedded_history(
        embedded_brief(EMBEDDED_MENTION, EMBEDDED_NO_PING), "(no messages)"
    )

    checked, server = await recheck(stored, blocked, max_lookups=2)

    assert checked == stored
    assert server.requests == []


async def test_a_rebuilt_brief_is_stored_with_a_ledger_that_matches_it():
    blocked, _api = await kai_selective()
    stored = embedded_history(embedded_brief(*EVERY_NOTIFICATION))

    checked, _server = await recheck(stored, blocked)

    brief_request = checked[0]
    ledger = brief_request["metadata"]["message_privacy"]
    lines = brief_request["parts"][0]["content"].count("\n") + 1
    assert sum(segment["lines"] for segment in ledger["segments"]) == lines
    assert json.dumps(stored) != json.dumps(checked)
