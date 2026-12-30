"""Saved channel names across wakes of a whole worker: what was sent to the
model stays as sent, unless a privacy rule needs the name gone."""

from __future__ import annotations

import json

import httpx
import pytest
from embedded_sample import stored_history
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, UserPromptPart
from redis.exceptions import ConnectionError as RedisConnectionError
from selective_fixture import (
    CHANNEL,
    GUILD,
    KAI,
    NIA,
    discord_records,
    mention_envelope,
)
from worker_harness import Guild, WorkerDiscord

from proactive_agent.cleared_names import ClearedNames
from proactive_agent.keys import cleared_names_key, legacy_history_key

FORUM = "555555555555555555"
UNRELATED = "333333333333333333"
OTHER = "700000000000000001"
POST = "700000000000000002"
RULES = {"nobody-restricted": {}, "unrelated-rule": {"user_ids": [UNRELATED]}}


def text_channel(channel_id: str, name: str) -> dict:
    return {"id": channel_id, "name": name, "type": 0, "guild_id": GUILD}


def post_by_nia(channel_id: str, name: str) -> dict:
    return {
        "id": channel_id,
        "name": name,
        "type": 11,
        "guild_id": GUILD,
        "parent_id": FORUM,
        "owner_id": NIA,
    }


@pytest.fixture
def channels(monkeypatch) -> dict[str, dict | int]:
    """Channels besides the fixture one, by id: Discord's answer for each,
    or the status it fails with."""
    answers: dict[str, dict | int] = {}
    fixture_handler = WorkerDiscord.handler

    def handler(self, request: httpx.Request) -> httpx.Response:
        prefix, _, channel_id = request.url.path.rpartition("/")
        if prefix.endswith("/channels") and channel_id in answers:
            answer = answers[channel_id]
            if isinstance(answer, int):
                return httpx.Response(answer, json={})
            return httpx.Response(200, json=answer)
        return fixture_handler(self, request)

    monkeypatch.setattr(WorkerDiscord, "handler", handler)
    return answers


def header(channel_id: str, name: str) -> str:
    return f"[#{name}, channel_id={channel_id}]"


async def guild_with_history(named: dict[str, str], **guild_options) -> Guild:
    """A guild whose saved history names these channels."""
    guild = Guild(discord_records(), **guild_options)
    brief = "\n".join(
        f"{header(channel_id, name)} [10:00 UTC, mode_change] Mode changed."
        for channel_id, name in named.items()
    )
    history = [ModelRequest(parts=[UserPromptPart(brief)])]
    await guild.redis.set(
        legacy_history_key(GUILD), ModelMessagesTypeAdapter.dump_json(history)
    )
    return guild


def saved(guild: Guild) -> list[dict]:
    return json.loads(stored_history(guild))


async def wake_twice_around(guild: Guild, change) -> tuple[list[dict], list[dict]]:
    """The history saved by a wake, and by a fresh worker's wake after
    ``change``; the same worker wakes in between."""
    worker = await guild.worker()
    await worker.wake(mention_envelope())
    before = saved(guild)
    change()
    await worker.wake(mention_envelope())
    assert saved(guild)[: len(before)] == before
    await worker.stop()
    reloaded = await guild.worker()
    await reloaded.wake(mention_envelope())
    after = saved(guild)
    await reloaded.stop()
    return before, after


CHANGES = {
    "channel-renamed": text_channel(OTHER, "renamed"),
    "channel-deleted": 404,
    "lookup-fails": 500,
}


@pytest.mark.parametrize("listing", RULES.values(), ids=RULES)
@pytest.mark.parametrize("answer", CHANGES.values(), ids=CHANGES)
async def test_saved_names_stay_whatever_discord_answers_later(
    channels, listing, answer
):
    channels[OTHER] = text_channel(OTHER, "alpha")
    channels[POST] = post_by_nia(POST, "Borrow checker help")
    guild = await guild_with_history({OTHER: "alpha", POST: "Borrow checker help"})
    await guild.set_list(**listing)

    def change():
        channels[OTHER] = answer
        channels[POST] = (
            post_by_nia(POST, "Solved") if isinstance(answer, dict) else answer
        )

    before, after = await wake_twice_around(guild, change)

    assert header(OTHER, "alpha") in json.dumps(before)
    assert header(POST, "Borrow checker help") in json.dumps(before)
    assert after[: len(before)] == before


@pytest.mark.parametrize("listing", RULES.values(), ids=RULES)
async def test_more_cleared_names_than_a_wake_may_look_up_stay(channels, listing):
    named = {str(710000000000000000 + index): f"room-{index}" for index in range(40)}
    channels.update({cid: text_channel(cid, name) for cid, name in named.items()})
    guild = await guild_with_history(named)
    await ClearedNames(guild.redis, GUILD).record(channels.values())
    channels.update(dict.fromkeys(named, 500))
    await guild.set_list(**listing)

    before, after = await wake_twice_around(guild, lambda: None)

    for channel_id, name in named.items():
        assert header(channel_id, name) in json.dumps(before)
    assert after[: len(before)] == before


@pytest.mark.parametrize("deleted", [False, True], ids=["renamed", "deleted"])
async def test_every_title_of_a_post_leaves_once_its_owner_opts_out(deleted):
    post = post_by_nia(CHANNEL, "First title")
    forum = {"id": FORUM, "name": "help", "type": 15, "guild_id": GUILD}
    guild = Guild(discord_records(), channel=post, listed_channels=[forum])
    await guild.set_list(user_ids=[UNRELATED])
    worker = await guild.worker()
    await worker.wake(
        mention_envelope().model_copy(update={"channel_name": post["name"]})
    )
    post["name"] = "Second title"
    await worker.wake(
        mention_envelope().model_copy(update={"channel_name": post["name"]})
    )
    assert "First title" in stored_history(guild)
    assert "Second title" in stored_history(guild)
    await worker.stop()

    if deleted:
        post.clear()
    await guild.set_list(user_ids=[UNRELATED, NIA])
    reloaded = await guild.worker()
    model_input = await reloaded.wake(mention_envelope())
    await reloaded.stop()

    for text in (model_input, stored_history(guild)):
        assert "First title" not in text
        assert "Second title" not in text


@pytest.mark.parametrize("listing", RULES.values(), ids=RULES)
async def test_a_new_name_is_added_once_and_the_old_one_stays(listing):
    channel = text_channel(CHANNEL, "general")
    guild = Guild(discord_records(), channel=channel)
    await guild.set_list(**listing)
    worker = await guild.worker()
    await worker.wake(mention_envelope())
    before = saved(guild)
    channel["name"] = "lounge"
    line = f"- channel #lounge (channel_id={CHANNEL})"

    await worker.wake(mention_envelope())
    renamed = saved(guild)
    await worker.wake(mention_envelope())
    await worker.stop()

    assert renamed[: len(before)] == before
    assert line in json.dumps(renamed[len(before) :])
    assert json.dumps(saved(guild)).count(line) == 1


@pytest.mark.parametrize("listing", RULES.values(), ids=RULES)
async def test_a_name_never_seen_is_hidden_only_under_a_rule(channels, listing):
    channels[OTHER] = 404
    guild = await guild_with_history({OTHER: "alpha"})
    await guild.set_list(**listing)

    before, after = await wake_twice_around(guild, lambda: None)

    assert (header(OTHER, "alpha") in json.dumps(before)) == (not listing)
    assert after[: len(before)] == before


async def wake_often(guild: Guild, wakes: int = 5) -> list[dict]:
    """The history after that many wakes of one worker, each of which left
    what was saved before it as it was."""
    worker = await guild.worker()
    history: list[dict] = []
    for _ in range(wakes):
        await worker.wake(mention_envelope())
        after = saved(guild)
        assert after[: len(history)] == history
        history = after
    await worker.stop()
    return history


FORUM_ROW = {"id": FORUM, "name": "help", "type": 15, "guild_id": GUILD}


def kais_post(name: str) -> dict:
    return {**post_by_nia(CHANNEL, name), "owner_id": KAI}


@pytest.mark.parametrize(
    "channel",
    [text_channel(CHANNEL, f"ticket-{NIA}"), kais_post(f"About {NIA}")],
    ids=["channel", "post"],
)
async def test_a_name_holding_an_opted_out_id_is_told_once(channel):
    listed = [channel] if channel["type"] == 0 else [FORUM_ROW]
    guild = Guild(discord_records(), channel=channel, listed_channels=listed)
    await guild.set_list(user_ids=[NIA])

    text = json.dumps(await wake_often(guild))

    assert NIA not in text
    assert "[blocked user]" in text
    assert text.count(f"(channel_id={CHANNEL})") == 1


async def test_a_name_recorded_before_its_member_opted_out_is_then_stable():
    channel = text_channel(CHANNEL, f"ticket-{NIA}")
    guild = Guild(discord_records(), channel=channel)
    await wake_often(guild, 1)
    await guild.set_list(user_ids=[NIA])
    channel["name"] = "moved-on"

    history = await wake_often(guild)

    assert "ticket-[blocked user]" in json.dumps(history)


@pytest.mark.parametrize("title", ["a (channel_id=1) b", "a, whose posts b"])
@pytest.mark.parametrize("listing", RULES.values(), ids=RULES)
async def test_a_title_like_the_lines_ending_is_told_once(title, listing):
    guild = Guild(
        discord_records(), channel=kais_post(title), listed_channels=[FORUM_ROW]
    )
    await guild.set_list(**listing)

    text = json.dumps(await wake_often(guild))

    assert text.count(f"(channel_id={CHANNEL})") == 1


async def test_a_purged_owner_is_not_stored_again_by_later_wakes():
    post = post_by_nia(CHANNEL, "Nia's title")
    guild = Guild(discord_records(), channel=post, listed_channels=[FORUM_ROW])
    await wake_often(guild, 1)
    key = cleared_names_key(GUILD)
    assert await guild.redis.hget(key, f"owner:{CHANNEL}") == NIA.encode()
    await guild.set_list(user_ids=[NIA])
    await ClearedNames(guild.redis, GUILD).forget_member(NIA)

    history = await wake_often(guild)

    assert await guild.redis.hget(key, f"owner:{CHANNEL}") is None
    assert "Nia's title" not in json.dumps(history)


async def test_a_purge_takes_the_id_out_of_remembered_names():
    redis = Guild().redis
    cleared = ClearedNames(redis, GUILD)
    await cleared.record([text_channel(OTHER, f"ticket-{NIA}")])

    await cleared.forget_member(NIA)

    assert await redis.hkeys(cleared_names_key(GUILD)) == [
        f"name:{OTHER}:ticket-[blocked user]".encode()
    ]


@pytest.mark.parametrize("listing", RULES.values(), ids=RULES)
async def test_a_header_by_name_alone_needs_a_current_channel_name_under_a_rule(
    listing,
):
    channel = text_channel(CHANNEL, "general")
    guild = Guild(discord_records(), channel=channel)
    header_line = "[#general] [2026-12-18T10:00:00Z, mode_change] Mode changed."
    history = [ModelRequest(parts=[UserPromptPart(header_line)])]
    await guild.redis.set(
        legacy_history_key(GUILD), ModelMessagesTypeAdapter.dump_json(history)
    )
    await guild.set_list(**listing)
    await wake_often(guild, 1)
    assert "[#general] [2026-12-18T10:00:00Z" in stored_history(guild)

    channel["name"] = "lounge"
    worker = await guild.worker()
    await worker.wake(mention_envelope())
    await worker.stop()

    kept = "[#general] [2026-12-18T10:00:00Z" in stored_history(guild)
    assert kept == (not listing)


async def test_a_failed_write_of_cleared_names_does_not_fail_the_wake(monkeypatch):
    guild = Guild(discord_records())
    await guild.set_list(user_ids=[UNRELATED])
    write = guild.redis.hset

    async def failing(name, *args, **kwargs):
        if name == cleared_names_key(GUILD):
            raise RedisConnectionError("down")
        return await write(name, *args, **kwargs)

    monkeypatch.setattr(guild.redis, "hset", failing)

    history = await wake_often(guild, 3)

    assert "#general" in json.dumps(history)
    assert not await guild.redis.exists(cleared_names_key(GUILD))
