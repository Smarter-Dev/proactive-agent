"""The embedded bot's own saved history, imported and replayed by the worker.

The files in fixtures/embedded_bot are copied unchanged from smarter-dev
(selective-bot-privacy, commit e0d7e223, tests/bot/fixtures). The embedded
bot wrote them in one real wake (AgentConsumer + KimiAgentRunner, then
ProactiveHistoryStore.write_guild) under its guild history key; regenerate
them there with ``uv run --all-groups python -m
tests.bot.selective_history_fixture``. Three versions of one history: with
the bot's ledgers, with every ledger removed, and with every ledger one
segment short of its text. The facts file lists each message and whether it
may be shown while kai allows only messages addressed to the bot.

Each version is imported from the guild history key, woken on twice (each
wake saved), reloaded by a fresh worker and woken on again. Every model
input and the stored history are checked against the facts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from selective_fixture import envelope
from worker_harness import Guild

from proactive_agent.keys import legacy_history_key

SAMPLE_DIRECTORY = Path(__file__).parent / "fixtures" / "embedded_bot"
FACTS = json.loads(
    (SAMPLE_DIRECTORY / "embedded_guild_history_mixed_facts.json").read_text()
)
VERSIONS = {
    "with-ledgers": "embedded_guild_history_mixed.json",
    "missing-ledgers": "embedded_guild_history_mixed_missing_ledger.json",
    "malformed-ledgers": "embedded_guild_history_mixed_malformed_ledger.json",
}

GUILD = FACTS["guild_id"]
CHANNEL = FACTS["channel_id"]
BOT = FACTS["bot_user_id"]
KAI = FACTS["selective_member_id"]
NIA = FACTS["other_member_id"]
MESSAGES = {message["id"]: message for message in FACTS["messages"]}
NIA_TOKIO, BOT_ANSWER, _, KAI_MENTION, KAI_NO_PING, _, _, _, _, NIA_MENTION = MESSAGES
# Replies as the sample's transcript shows them: kai's no-ping reply answers
# the bot's message, kai's reply to nia answers nia's question.
REPLIED_TO = {KAI_NO_PING: BOT_ANSWER, "1555912300953600015": NIA_TOKIO}

# Text the embedded bot wrote from kai's other messages, found nowhere in a
# message's content: the skim, the summaries and the recovery's quote.
SUMMARIES_OF_HIDDEN_MESSAGES = (
    "skim: kai and nia talked about benchmarks",
    "kai and nia talk about the private benchmark",
    "kai keeps talking with nia about the private benchmark",
)


def content_lines(visible: bool) -> list[str]:
    """Each line of every message the facts say is (or is not) visible,
    and each attachment link."""
    return [
        text
        for message in FACTS["messages"]
        if message["visible_while_selective"] is visible
        for text in (*message["content"].split("\n"), *message["attachments"])
    ]


SHOWN = content_lines(visible=True)
WITHHELD = content_lines(visible=False)


def _author(user_id: str) -> dict:
    names = {KAI: "kai", NIA: "nia", BOT: "smarter-bot"}
    return {"id": user_id, "username": names[user_id], "bot": user_id == BOT}


def discord_records() -> dict[str, dict]:
    """The sample's messages as Discord returns them now."""
    records: dict[str, dict] = {}
    for minute, message in enumerate(FACTS["messages"], 10):
        content = message["content"]
        record = {
            "id": message["id"],
            "type": 0,
            "timestamp": f"2026-10-03T12:00:{minute:02d}.000000+00:00",
            "author": _author(message["author_id"]),
            "content": content,
            "mentions": [_author(BOT)] if f"<@{BOT}>" in content else [],
            "mention_everyone": content.startswith("@everyone"),
            "attachments": [
                {"filename": url.rsplit("/", 1)[1], "url": url}
                for url in message["attachments"]
            ],
        }
        replied_to = REPLIED_TO.get(message["id"])
        if replied_to is not None:
            record = {
                **record,
                "type": 19,
                "message_reference": {"message_id": replied_to, "channel_id": CHANNEL},
                "referenced_message": records[replied_to],
            }
        records[message["id"]] = record
    return records


def nias_new_mention():
    message = MESSAGES[NIA_MENTION]
    return envelope(
        "mention",
        f"You were @mentioned by nia (username nia, id {NIA}) in message "
        f"id={NIA_MENTION} (sent_at=2026-10-03T12:00:19Z):\n> {message['content']}",
        (NIA_MENTION,),
    )


def contains(model_input: str, text: str) -> bool:
    return json.dumps(text)[1:-1] in model_input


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
    saved_by_the_bot = (SAMPLE_DIRECTORY / sample_file).read_text()
    await guild.redis.set(legacy_history_key(GUILD), saved_by_the_bot)
    await guild.set_list(directed_only_user_ids=[KAI])

    importer = await guild.worker()
    imported = await importer.wake(nias_new_mention())
    saved_twice = await importer.wake(nias_new_mention())
    await importer.stop()
    reloaded = await guild.worker()
    after_reload = await reloaded.wake(nias_new_mention())
    await reloaded.stop()

    for model_input in (imported, saved_twice, after_reload):
        for line in SHOWN:
            assert contains(model_input, line), line
        for line in (*WITHHELD, *SUMMARIES_OF_HIDDEN_MESSAGES):
            assert not contains(model_input, line), line
    stored = json.dumps(guild.api.durable[GUILD].history)
    for line in (*WITHHELD, *SUMMARIES_OF_HIDDEN_MESSAGES):
        assert not contains(stored, line), line


ASIDE = "1555912300953600012"
ASIDE_NOW_A_MENTION = f"<@{BOT}> kai now asks the bot about the lease scan"
MENTION_NOW_AN_ASIDE = "kai edited this to stop asking the bot"


def discord_records_after_edits() -> dict[str, dict]:
    """Discord now: kai has edited the old aside into a real mention of the
    bot, and the old mention into an aside. The saved history still holds
    both messages as they were sent."""
    records = discord_records()
    edited = "2026-10-03T13:00:00.000000+00:00"
    return {
        **records,
        ASIDE: {
            **records[ASIDE],
            "content": ASIDE_NOW_A_MENTION,
            "mentions": [_author(BOT)],
            "attachments": [],
            "edited_timestamp": edited,
        },
        KAI_MENTION: {
            **records[KAI_MENTION],
            "content": MENTION_NOW_AN_ASIDE,
            "mentions": [],
            "edited_timestamp": edited,
        },
    }


def message_lines(message_id: str) -> list[str]:
    message = MESSAGES[message_id]
    return [*message["content"].split("\n"), *message["attachments"]]


@pytest.mark.parametrize(
    "sample_file",
    [VERSIONS["missing-ledgers"], VERSIONS["malformed-ledgers"]],
    ids=["missing-ledgers", "malformed-ledgers"],
)
async def test_saved_text_without_a_ledger_is_shown_as_discord_shows_it_now(
    sample_file,
):
    """With no ledger to trust, what the model sees and the evidence it was
    checked against both come from Discord's current response: the aside
    edited into a mention is shown as edited, and the mention edited into
    an aside is withheld. Neither message's saved text survives."""
    guild = Guild(discord_records_after_edits())
    saved_by_the_bot = (SAMPLE_DIRECTORY / sample_file).read_text()
    await guild.redis.set(legacy_history_key(GUILD), saved_by_the_bot)
    await guild.set_list(directed_only_user_ids=[KAI])

    importer = await guild.worker()
    imported = await importer.wake(nias_new_mention())
    saved_twice = await importer.wake(nias_new_mention())
    await importer.stop()
    reloaded = await guild.worker()
    after_reload = await reloaded.wake(nias_new_mention())
    await reloaded.stop()

    saved_text = (*message_lines(ASIDE), *message_lines(KAI_MENTION))
    for model_input in (imported, saved_twice, after_reload):
        assert contains(model_input, ASIDE_NOW_A_MENTION)
        assert not contains(model_input, MENTION_NOW_AN_ASIDE)
        for line in (*saved_text, *SUMMARIES_OF_HIDDEN_MESSAGES):
            assert not contains(model_input, line), line
    stored = json.dumps(guild.api.durable[GUILD].history)
    for line in (*saved_text, MENTION_NOW_AN_ASIDE):
        assert not contains(stored, line), line
