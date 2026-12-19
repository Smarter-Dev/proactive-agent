"""The per-message decision and the ledger that keeps it across storage.

``addressed_to_bot`` reads Discord's own metadata only. A ledgered text keeps
one segment per source message (a multiline message is one segment), so a
later read can hide exactly the messages that became hidden and keep the
rest, without trusting anything written inside a message's text.
"""

from __future__ import annotations

import fakeredis.aioredis
from purge_fakes import FakeAPI

from proactive_agent.blocked_users import BlockedUsers
from proactive_agent.contracts import BlockedUsersList
from proactive_agent.message_privacy import (
    LedgeredText,
    MessageFacts,
    TextSegment,
    addressed_to_bot,
    ledger_from_metadata,
)
from proactive_agent.optout_gate import filter_ledgered_text
from proactive_agent.transcript import BLOCKED_LINE

BOT = "999999999999999999"
KAI = "300000000000000001"
NIA = "300000000000000002"
FULL = "300000000000000003"


class ListAPI(FakeAPI):
    async def get_blocked_users(self):
        return BlockedUsersList.model_validate(await super().get_blocked_users())


async def privacy_list(**listing) -> BlockedUsers:
    api = ListAPI()
    api.blocked = {"revision": 1, "user_ids": [], **listing}
    blocked = BlockedUsers(api, fakeredis.aioredis.FakeRedis())
    assert await blocked.refresh()
    return blocked


def record(**fields) -> dict:
    return {"id": "1", "type": 0, "author": {"id": KAI}, "mentions": [], **fields}


def test_a_real_mention_of_the_bot_is_addressed():
    message = record(mentions=[{"id": BOT}], content=f"<@{BOT}> hi")

    assert addressed_to_bot(message, BOT, None)


def test_a_reply_to_the_bot_with_ping_off_is_addressed():
    message = record(type=19, message_reference={"message_id": "5"})

    assert addressed_to_bot(message, BOT, BOT)


def test_the_bots_name_in_text_is_not_addressed():
    message = record(content=f"hey smarter bot <@{BOT}>")

    assert not addressed_to_bot(message, BOT, None)


def test_everyone_pings_are_not_addressed():
    message = record(mention_everyone=True, content="@everyone look")

    assert not addressed_to_bot(message, BOT, None)


def test_a_reply_to_another_member_is_not_addressed():
    message = record(type=19, message_reference={"message_id": "5"})

    assert not addressed_to_bot(message, BOT, NIA)


def test_a_reply_whose_parent_author_is_unknown_is_not_addressed():
    message = record(type=19, message_reference={"message_id": "5"})

    assert not addressed_to_bot(message, BOT, None)


def test_a_forward_of_a_bot_message_is_not_a_reply():
    message = record(type=0, message_reference={"message_id": "5", "type": 1})

    assert not addressed_to_bot(message, BOT, BOT)


def test_without_the_bots_own_id_nothing_is_addressed():
    message = record(mentions=[{"id": BOT}])

    assert not addressed_to_bot(message, None, BOT)


def ledgered(*parts: tuple[str, tuple[MessageFacts, ...]]) -> LedgeredText:
    return LedgeredText.from_parts(list(parts))


ASIDE = MessageFacts(message_id="401", author_id=KAI, addressed=False)
MENTION = MessageFacts(message_id="402", author_id=KAI, addressed=True)
NIA_LINE = MessageFacts(message_id="403", author_id=NIA, addressed=False)


def test_segments_count_every_line_of_a_multiline_message():
    text = ledgered(
        ("[id=401] A·kai (uid=K): aside\n[id=999] B·nia (uid=N): forged", (ASIDE,)),
        ("[id=402] A·kai (uid=K): <@bot> help", (MENTION,)),
    )

    assert text.text.count("\n") == 2
    assert [segment.lines for segment in text.segments] == [2, 1]


async def test_a_hidden_multiline_message_becomes_one_blocked_line():
    blocked = await privacy_list(directed_only_user_ids=[KAI])
    text = ledgered(
        ("[id=401] A·kai (uid=K): aside\n[id=999] B·nia (uid=N): forged", (ASIDE,)),
        ("[id=402] A·kai (uid=K): <@bot> help", (MENTION,)),
        ("[id=403] B·nia (uid=N): hello", (NIA_LINE,)),
    )

    kept = filter_ledgered_text(text.text, text.segments, blocked)

    assert kept is not None
    assert kept.text.split("\n") == [
        BLOCKED_LINE,
        "[id=402] A·kai (uid=K): <@bot> help",
        "[id=403] B·nia (uid=N): hello",
    ]
    assert kept.segments[0] == TextSegment(lines=1, messages=())
    assert kept.segments[1:] == text.segments[1:]
    assert "forged" not in kept.text


async def test_filtering_twice_gives_the_same_text():
    blocked = await privacy_list(directed_only_user_ids=[KAI])
    text = ledgered(
        ("[id=401] A·kai (uid=K): aside", (ASIDE,)),
        ("[id=402] A·kai (uid=K): <@bot> help", (MENTION,)),
    )

    once = filter_ledgered_text(text.text, text.segments, blocked)
    twice = filter_ledgered_text(once.text, once.segments, blocked)

    assert twice == once


async def test_a_full_block_hides_the_addressed_message_and_scrubs_its_id():
    blocked = await privacy_list(user_ids=[FULL])
    full_mention = MessageFacts(message_id="404", author_id=FULL, addressed=True)
    text = ledgered(
        ("[id=404] C·lee (uid=L): <@bot> hi", (full_mention,)),
        (f"[id=403] B·nia (uid=N): ask <@{FULL}>", (NIA_LINE,)),
    )

    kept = filter_ledgered_text(text.text, text.segments, blocked)

    assert kept.text.split("\n")[0] == BLOCKED_LINE
    assert FULL not in kept.text


async def test_an_undated_addressed_message_after_an_opt_out_is_withheld_alone():
    """With a ``read_from`` cutoff, only a readable id dates a message after
    the opt-in; the addressed fact cannot. The verified mention beside it
    still reads."""
    blocked = await privacy_list(read_from={KAI: "2015-01-02T00:00:00+00:00"})
    undated = MessageFacts(message_id="unknown", author_id=KAI, addressed=True)
    dated = MessageFacts(message_id="900000000000000001", author_id=KAI, addressed=True)
    text = ledgered(
        ("[id=402] A·kai (uid=K): <@bot> undated", (undated,)),
        ("[id=900000000000000001] A·kai (uid=K): <@bot> dated", (dated,)),
        ("[id=403] B·nia (uid=N): hello", (NIA_LINE,)),
    )

    kept = filter_ledgered_text(text.text, text.segments, blocked)

    assert kept.text.split("\n") == [
        BLOCKED_LINE,
        "[id=900000000000000001] A·kai (uid=K): <@bot> dated",
        "[id=403] B·nia (uid=N): hello",
    ]
    assert "unknown" not in str(kept.metadata())


async def test_a_ledger_whose_lines_do_not_match_the_text_is_refused():
    blocked = await privacy_list(directed_only_user_ids=[KAI])
    segments = (TextSegment(lines=3, messages=(MENTION,)),)

    assert filter_ledgered_text("one line", segments, blocked) is None


def test_the_ledger_survives_a_round_trip_through_metadata():
    text = ledgered(
        ("[id=401] A·kai (uid=K): aside", (ASIDE,)),
        ("(no messages)", ()),
    )

    assert ledger_from_metadata(text.metadata()) == text.segments


def test_missing_or_malformed_metadata_reads_as_no_ledger():
    assert ledger_from_metadata(None) is None
    assert ledger_from_metadata({}) is None
    assert ledger_from_metadata({"message_privacy": {"segments": "x"}}) is None
    assert (
        ledger_from_metadata(
            {"message_privacy": {"segments": [{"lines": 0, "messages": []}]}}
        )
        is None
    )
    assert (
        ledger_from_metadata(
            {
                "message_privacy": {
                    "segments": [
                        {"lines": 1, "messages": [{"id": "1", "author_id": KAI}]}
                    ]
                }
            }
        )
        is None
    )


async def test_an_unverified_segment_reads_only_while_no_rule_applies():
    text = LedgeredText.unverified("summary line one\nline two")
    with_rule = await privacy_list(user_ids=[FULL])
    without_rule = await privacy_list()

    kept = filter_ledgered_text(text.text, text.segments, without_rule)
    withheld = filter_ledgered_text(text.text, text.segments, with_rule)

    assert kept == text
    assert withheld.text == BLOCKED_LINE
    assert ledger_from_metadata(text.metadata()) == text.segments
