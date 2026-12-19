"""The embedded bot's saved guild history, as the worker tests read it.

The files in fixtures/embedded_bot are copied unchanged from smarter-dev
(selective-bot-privacy, tests/bot/fixtures): the four mixed files from
commit e0d7e223, unchanged since, the first six variants from commit
1146aadd, and the seventh variant with the facts of all seven from commit
18643c67. The embedded bot wrote the mixed files in one real
wake (AgentConsumer + KimiAgentRunner, then ProactiveHistoryStore.write_guild)
under its guild history key; regenerate them there with ``uv run
--all-groups python -m tests.bot.selective_history_fixture``. Three versions
of one history: with the bot's ledgers, with every ledger removed, and with
every ledger one segment short of its text. The facts file lists each
message and whether it may be shown while kai allows only messages addressed
to the bot.

The variants (``tests.bot.notification_format_variants`` there) change only
the notification headers of one mixed file: formats older bots wrote, a
thread label holding brackets, and a thread whose title ola wrote. The
seventh keeps the headers and saves ola's title as the channel's label in
the brief's watch heading and a ``list_channels`` result.
VARIANT_FACTS says, for each, the file it was made from and what must never
be read from it.
"""

from __future__ import annotations

import json
from pathlib import Path

from selective_fixture import envelope
from worker_harness import Guild

from proactive_agent.keys import legacy_history_key

SAMPLE_DIRECTORY = Path(__file__).parent / "fixtures" / "embedded_bot"
FACTS = json.loads(
    (SAMPLE_DIRECTORY / "embedded_guild_history_mixed_facts.json").read_text()
)
VARIANT_FACTS = json.loads(
    (SAMPLE_DIRECTORY / "embedded_guild_history_variants_facts.json").read_text()
)
VERSIONS = {
    "with-ledgers": "embedded_guild_history_mixed.json",
    "missing-ledgers": "embedded_guild_history_mixed_missing_ledger.json",
    "malformed-ledgers": "embedded_guild_history_mixed_malformed_ledger.json",
}
UNLEDGERED_VERSIONS = {
    name: VERSIONS[name] for name in ("missing-ledgers", "malformed-ledgers")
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


def message_lines(message_id: str) -> list[str]:
    message = MESSAGES[message_id]
    return [*message["content"].split("\n"), *message["attachments"]]


def author(user_id: str) -> dict:
    names = {KAI: "kai", NIA: "nia", BOT: "smarter-bot"}
    return {"id": user_id, "username": names[user_id], "bot": user_id == BOT}


def discord_records(contents: dict[str, str] | None = None) -> dict[str, dict]:
    """The sample's messages as Discord returns them now; ``contents``
    replaces the text (and drops the attachments) of the messages it names."""
    replaced = contents or {}
    records: dict[str, dict] = {}
    for minute, message in enumerate(FACTS["messages"], 10):
        content = replaced.get(message["id"], message["content"])
        attachments = [] if message["id"] in replaced else message["attachments"]
        record = {
            "id": message["id"],
            "type": 0,
            "timestamp": f"2026-10-03T12:00:{minute:02d}.000000+00:00",
            "author": author(message["author_id"]),
            "content": content,
            "mentions": [author(BOT)] if f"<@{BOT}>" in content else [],
            "mention_everyone": content.startswith("@everyone"),
            "attachments": [
                {"filename": url.rsplit("/", 1)[1], "url": url} for url in attachments
            ],
        }
        if message["id"] in replaced:
            record = {**record, "edited_timestamp": "2026-10-03T13:00:00.000000+00:00"}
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


def sample_text(sample_file: str) -> str:
    return (SAMPLE_DIRECTORY / sample_file).read_text()


SELECTIVE_KAI = {"directed_only_user_ids": [KAI]}


async def imported_and_replayed(
    guild: Guild, saved_by_the_bot: str, listing: dict = SELECTIVE_KAI
) -> list[str]:
    """Every model input of three wakes on a history the embedded bot saved
    under its guild history key, under ``listing`` (kai selective unless
    given): two by the worker that imports it (each saved), one by a fresh
    worker that reloads it."""
    await guild.redis.set(legacy_history_key(GUILD), saved_by_the_bot)
    await guild.set_list(**listing)
    importer = await guild.worker()
    imported = await importer.wake(nias_new_mention())
    saved_twice = await importer.wake(nias_new_mention())
    await importer.stop()
    reloaded = await guild.worker()
    after_reload = await reloaded.wake(nias_new_mention())
    await reloaded.stop()
    return [imported, saved_twice, after_reload]


def stored_history(guild: Guild) -> str:
    return json.dumps(guild.api.durable[GUILD].history)
