"""The worker end to end: what the model is sent, wake after wake.

Kai's mixed history (an aside with a file, a real @mention, a no-ping reply
to the bot, a reply to nia and a plain follow-up) goes through real wakes of
a GuildRuntime: notifications checked with Discord, a channel read, the
history saved through the writer, reloaded from Redis or Postgres, and
replayed to the model. Once kai allows only messages addressed to the bot,
the mention and the no-ping reply are in every later model input and the
other three are in none.
"""

from __future__ import annotations

import json

import fakeredis.aioredis
import pytest
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
)
from selective_fixture import (
    ALLOWED_TEXTS,
    ASIDE,
    ASIDE_FILE,
    ASIDE_SUMMARY_TEXT,
    ASIDE_TEXT,
    BOT,
    EMBEDDED_ATTACHMENT,
    EMBEDDED_MENTION,
    EMBEDDED_NO_PING,
    EMBEDDED_RECOVERY,
    EMBEDDED_SUMMARY,
    GUILD,
    HIDDEN_TEXTS,
    KAI,
    LEGACY_MENTION,
    LEGACY_NO_PING,
    LEGACY_SUMMARY,
    MALFORMED_LEDGERS,
    MENTION,
    MENTION_TEXT,
    NIA,
    NIA_QUESTION,
    NIA_TEXT,
    NO_PING_REPLY,
    NO_PING_TEXT,
    RECOVERED_IDS,
    RECOVERY_NAMING_NIA,
    SUMMARY_TEXT,
    ListAPI,
    discord_records,
    embedded_brief,
    embedded_history,
    envelope,
    legacy_brief,
    mention_envelope,
    no_ping_envelope,
    stored_channel_read,
    summary_envelope,
    without_reply_previews,
)
from worker_harness import Guild

from proactive_agent.blocked_users import BlockedUsers
from proactive_agent.history import (
    build_snapshot,
)
from proactive_agent.keys import history_key, legacy_history_key

NIA_MENTION_BODY = (
    f"You were @mentioned by nia (username nia, id {NIA}) in message "
    f"id={NIA_QUESTION} (sent_at=2026-12-18T10:05:00Z):\n> {NIA_TEXT}"
)


def nia_mention():
    return envelope("mention", NIA_MENTION_BODY, (NIA_QUESTION,))


def kais_wake() -> tuple:
    """Kai's mention and no-ping reply, a summary written from them, and a
    summary of the aside."""
    return (
        mention_envelope(),
        no_ping_envelope(),
        summary_envelope((MENTION, NO_PING_REPLY), (MENTION, NO_PING_REPLY)),
        summary_envelope((ASIDE,), (ASIDE,), text=ASIDE_SUMMARY_TEXT),
    )


def assert_only_the_allowed(model_input: str) -> None:
    for allowed in ALLOWED_TEXTS:
        assert json.dumps(allowed)[1:-1] in model_input, allowed
    for hidden in (*HIDDEN_TEXTS, ASIDE_SUMMARY_TEXT):
        assert json.dumps(hidden)[1:-1] not in model_input, hidden


def contains(model_input: str, text: str) -> bool:
    return json.dumps(text)[1:-1] in model_input


@pytest.mark.parametrize(
    "records",
    [discord_records(), without_reply_previews(discord_records())],
    ids=["reply-previews", "reply-author-fetched"],
)
async def test_selective_from_the_start_across_wakes_saves_and_reloads(records):
    guild = Guild(records)
    await guild.set_list(directed_only_user_ids=[KAI])
    first = await guild.worker()

    kai_input = await first.wake(*kais_wake(), read_channel=True)
    nia_input = await first.wake(nia_mention())
    await first.stop()
    reloaded = await guild.worker()
    reloaded_input = await reloaded.wake(nia_mention())
    await reloaded.stop()

    for model_input in (kai_input, nia_input, reloaded_input):
        assert_only_the_allowed(model_input)
        assert contains(model_input, SUMMARY_TEXT)
        assert contains(model_input, NIA_TEXT)


async def test_tightening_to_selective_keeps_the_mention_and_the_no_ping_reply():
    guild = Guild()
    first = await guild.worker()
    everything = await first.wake(*kais_wake(), read_channel=True)
    await first.stop()
    # The worker's channel read never names a file; the summary of the aside
    # is how the lease scan reached the model.
    assert contains(everything, ASIDE_TEXT)
    assert contains(everything, ASIDE_SUMMARY_TEXT)
    assert not contains(everything, ASIDE_FILE)

    await guild.set_list(directed_only_user_ids=[KAI])
    second = await guild.worker()
    after_switch = await second.wake(nia_mention())
    again = await second.wake(nia_mention())
    await second.stop()

    assert_only_the_allowed(after_switch)
    assert_only_the_allowed(again)
    stored = json.dumps(guild.api.durable[GUILD].history)
    for hidden in HIDDEN_TEXTS:
        assert json.dumps(hidden)[1:-1] not in stored, hidden


async def test_widening_again_does_not_bring_hidden_messages_back():
    guild = Guild()
    await guild.set_list(directed_only_user_ids=[KAI])
    first = await guild.worker()
    await first.wake(*kais_wake(), read_channel=True)
    await first.stop()

    await guild.set_list()
    second = await guild.worker()
    widened = await second.wake(nia_mention())
    await second.stop()

    assert_only_the_allowed(widened)


async def test_a_full_block_removes_every_message_of_the_member():
    guild = Guild()
    await guild.set_list(directed_only_user_ids=[KAI])
    first = await guild.worker()
    await first.wake(*kais_wake(), read_channel=True)
    await first.stop()

    await guild.set_list(user_ids=[KAI])
    second = await guild.worker()
    blocked = await second.wake(nia_mention())
    await second.stop()

    for text in (*ALLOWED_TEXTS, *HIDDEN_TEXTS, SUMMARY_TEXT):
        assert not contains(blocked, text), text
    assert KAI not in blocked
    assert contains(blocked, NIA_TEXT)


async def test_messages_from_before_an_opt_in_stay_hidden_even_when_addressed():
    """Kai opted out, then back in to addressed messages only: everything
    written before opting back in stays hidden, the mention included."""
    guild = Guild()
    await guild.set_list(
        directed_only_user_ids=[KAI],
        read_from={KAI: "2026-12-19T00:00:00+00:00"},
    )
    worker = await guild.worker()

    model_input = await worker.wake(*kais_wake(), read_channel=True)
    await worker.stop()

    for text in (*ALLOWED_TEXTS, *HIDDEN_TEXTS, SUMMARY_TEXT):
        assert not contains(model_input, text), text
    assert contains(model_input, NIA_TEXT)


async def test_a_summary_queued_before_a_source_became_hidden_is_withheld():
    """Queued while kai allowed everything, read after kai tightened."""
    guild = Guild()
    queued = summary_envelope((ASIDE,), (ASIDE,), text=ASIDE_SUMMARY_TEXT)
    await guild.set_list(directed_only_user_ids=[KAI])
    worker = await guild.worker()

    model_input = await worker.wake(queued, mention_envelope())
    await worker.stop()

    assert not contains(model_input, ASIDE_SUMMARY_TEXT)
    assert contains(model_input, MENTION_TEXT)


# -- older snapshots restored after a Redis miss --------------------------------


async def test_a_ledgered_postgres_snapshot_restored_after_a_redis_miss():
    """Written while kai allowed everything; restored from Postgres after
    kai tightened."""
    guild = Guild()
    first = await guild.worker()
    await first.wake(*kais_wake(), read_channel=True)
    await first.stop()
    await guild.redis.delete(history_key(GUILD))

    await guild.set_list(directed_only_user_ids=[KAI])
    restored = await guild.worker()
    model_input = await restored.wake(nia_mention())
    await restored.stop()

    assert_only_the_allowed(model_input)
    assert contains(model_input, NIA_TEXT)


async def pre_ledger_history() -> list[dict]:
    """A wake saved by a worker from before ledgers: an unledgered brief
    with kai's mention, no-ping reply and a summary of the aside, then an
    unledgered read of the whole channel."""
    no_rules, _api = await privacy_list_for_saving()
    brief = legacy_brief(LEGACY_MENTION, LEGACY_NO_PING, LEGACY_SUMMARY)
    read = await stored_channel_read(no_rules, ledgered=False)
    answer = json.loads(
        ModelMessagesTypeAdapter.dump_json(
            [ModelResponse(parts=[TextPart("answered kai")])]
        )
    )
    return [*brief, *read, *answer]


async def privacy_list_for_saving():
    api = ListAPI()
    api.blocked = {"revision": 1, "user_ids": []}
    blocked = BlockedUsers(api, fakeredis.aioredis.FakeRedis())
    assert await blocked.refresh()
    return blocked, api


async def test_a_pre_ledger_postgres_snapshot_is_rechecked_with_discord():
    guild = Guild()
    guild.api.durable[GUILD] = build_snapshot(
        GUILD, await pre_ledger_history(), revision=2
    )
    await guild.set_list(directed_only_user_ids=[KAI])

    restored = await guild.worker()
    model_input = await restored.wake(nia_mention())
    saved_again = await restored.wake(nia_mention())
    await restored.stop()

    assert_only_the_allowed(model_input)
    assert_only_the_allowed(saved_again)


# -- the embedded bot's history, imported ---------------------------------------


@pytest.mark.parametrize(
    "metadata",
    [None, {"message_privacy": "not a ledger"}],
    ids=["missing-metadata", "invalid-metadata"],
)
async def test_the_embedded_bots_history_is_imported_and_saved_twice(metadata):
    guild = Guild()
    legacy = await pre_ledger_history()
    for message in legacy:
        for part in message["parts"]:
            if part.get("part_kind") == "tool-return":
                part["metadata"] = metadata
    await guild.redis.set(legacy_history_key(GUILD), json.dumps(legacy))
    await guild.set_list(directed_only_user_ids=[KAI])

    importer = await guild.worker()
    imported = await importer.wake(nia_mention())
    saved_twice = await importer.wake(nia_mention())
    await importer.stop()
    reloaded = await guild.worker()
    after_reload = await reloaded.wake(nia_mention())
    await reloaded.stop()

    for model_input in (imported, saved_twice, after_reload):
        assert_only_the_allowed(model_input)
        assert contains(model_input, NIA_TEXT)


@pytest.mark.parametrize("ledger", MALFORMED_LEDGERS.values(), ids=MALFORMED_LEDGERS)
async def test_the_embedded_bots_own_formats_are_imported_and_saved_twice(ledger):
    """ISO-stamped transcript lines and notification headers, as the
    embedded bot writes them, with no usable ledger."""
    guild = Guild()
    legacy = embedded_history(
        embedded_brief(
            EMBEDDED_MENTION, EMBEDDED_NO_PING, EMBEDDED_SUMMARY, EMBEDDED_RECOVERY
        ),
        brief_metadata=ledger,
        read_metadata=ledger,
    )
    await guild.redis.set(legacy_history_key(GUILD), json.dumps(legacy))
    await guild.set_list(directed_only_user_ids=[KAI])

    importer = await guild.worker()
    imported = await importer.wake(nia_mention())
    saved_twice = await importer.wake(nia_mention())
    await importer.stop()
    reloaded = await guild.worker()
    after_reload = await reloaded.wake(nia_mention())
    await reloaded.stop()

    for model_input in (imported, saved_twice, after_reload):
        assert_only_the_allowed(model_input)
        assert not contains(model_input, EMBEDDED_ATTACHMENT)
        assert contains(model_input, NIA_TEXT)
    stored = json.dumps(guild.api.durable[GUILD].history)
    for hidden in (*HIDDEN_TEXTS, ASIDE_SUMMARY_TEXT):
        assert json.dumps(hidden)[1:-1] not in stored, hidden


async def test_an_imported_aside_since_edited_into_a_mention_reads_as_edited():
    edited = f"<@{BOT}> what happens to my deposit?"
    records = discord_records()
    records[ASIDE] = {
        **records[ASIDE],
        "content": edited,
        "attachments": [],
        "mentions": [{"id": BOT, "username": "smarter", "bot": True}],
    }
    guild = Guild(records)
    legacy = embedded_history(embedded_brief(EMBEDDED_MENTION))
    await guild.redis.set(legacy_history_key(GUILD), json.dumps(legacy))
    await guild.set_list(directed_only_user_ids=[KAI])

    importer = await guild.worker()
    imported = await importer.wake(nia_mention())
    await importer.stop()
    reloaded = await guild.worker()
    after_reload = await reloaded.wake(nia_mention())
    await reloaded.stop()

    for model_input in (imported, after_reload):
        assert contains(model_input, edited)
        assert contains(model_input, MENTION_TEXT)
        assert not contains(model_input, ASIDE_TEXT)
        assert not contains(model_input, ASIDE_FILE)


# -- restart recoveries --------------------------------------------------------


async def test_a_queued_recovery_keeps_allowed_messages_when_one_author_opted_out():
    """Nia opted out after the recovery was queued; kai allows only messages
    addressed to the bot. Kai's mention and no-ping reply still reach the
    model, nothing of nia's or of kai's aside does."""
    guild = Guild()
    await guild.set_list(user_ids=[NIA], directed_only_user_ids=[KAI])
    worker = await guild.worker()

    recovery = envelope("recovery", RECOVERY_NAMING_NIA, RECOVERED_IDS)
    model_input = await worker.wake(recovery)
    await worker.stop()

    assert contains(model_input, MENTION_TEXT)
    assert contains(model_input, NO_PING_TEXT)
    for hidden in (*HIDDEN_TEXTS, NIA_TEXT):
        assert not contains(model_input, hidden), hidden
    assert NIA not in model_input
