"""DiscordREST, the boundary where a Discord message becomes model input,
for a member who allows only messages addressed to the bot."""

from __future__ import annotations

import httpx
import pytest
from purge_fakes import CHANNEL, GUILD
from selective_fixture import (
    ASIDE,
    BOT,
    BOT_ANSWER,
    FOLLOW_UP,
    KAI,
    MENTION,
    NIA_QUESTION,
    NO_PING_REPLY,
    REPLY_TO_NIA,
    FakeDiscordServer,
    discord_records,
    privacy_list,
    without_reply_previews,
)

from proactive_agent.discord import DiscordRESTError
from proactive_agent.types import BlockedMessage, ChannelMessage


def visible_ids(messages) -> list[str]:
    return [m.id for m in messages if isinstance(m, ChannelMessage)]


async def read_channel(server: FakeDiscordServer, blocked, *, identify=True):
    discord = server.client(blocked)
    if identify:
        assert (await discord.identify())["id"] == BOT
    messages = await discord.channel_history(CHANNEL, guild_id=GUILD)
    await discord.close()
    return messages


async def test_identify_learns_the_bots_own_id():
    server = FakeDiscordServer()
    discord = server.client(None)

    me = await discord.identify()

    assert me["id"] == BOT
    assert discord.bot_user_id == BOT
    await discord.close()


async def test_only_the_mention_and_the_no_ping_reply_of_a_selective_member_read():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])

    messages = await read_channel(FakeDiscordServer(), blocked)

    assert visible_ids(messages) == [MENTION, BOT_ANSWER, NO_PING_REPLY, NIA_QUESTION]
    assert sum(isinstance(m, BlockedMessage) for m in messages) == 3
    by_id = {m.id: m for m in messages if isinstance(m, ChannelMessage)}
    assert by_id[MENTION].addressed_to_bot
    assert by_id[NO_PING_REPLY].addressed_to_bot
    assert not by_id[NIA_QUESTION].addressed_to_bot


async def test_addressed_facts_are_recorded_for_everyone_without_rules():
    messages = await read_channel(FakeDiscordServer(), None)

    by_id = {m.id: m for m in messages}
    assert len(by_id) == 7
    assert [i for i, m in by_id.items() if m.addressed_to_bot] == [
        MENTION,
        NO_PING_REPLY,
    ]


async def test_a_missing_reply_preview_is_resolved_through_discord():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])
    server = FakeDiscordServer(without_reply_previews(discord_records()))

    messages = await read_channel(server, blocked)

    assert visible_ids(messages) == [MENTION, BOT_ANSWER, NO_PING_REPLY, NIA_QUESTION]
    assert f"/api/v10/channels/{CHANNEL}/messages/{BOT_ANSWER}" in server.requests


async def test_a_reply_to_a_deleted_message_cannot_be_verified_and_hides():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])
    records = discord_records()
    records[NO_PING_REPLY] = {**records[NO_PING_REPLY], "referenced_message": None}

    messages = await read_channel(FakeDiscordServer(records), blocked)

    assert NO_PING_REPLY not in visible_ids(messages)


async def test_a_reply_whose_parent_is_gone_from_discord_hides():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])
    records = without_reply_previews(discord_records())
    del records[BOT_ANSWER]

    messages = await read_channel(FakeDiscordServer(records), blocked)

    assert NO_PING_REPLY not in visible_ids(messages)


async def test_a_failing_parent_lookup_is_an_error_not_a_guess():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])
    server = FakeDiscordServer(without_reply_previews(discord_records()))
    original = server.handler

    def failing(request):
        if request.url.path.endswith(f"/messages/{BOT_ANSWER}"):
            return httpx.Response(500, json={})
        return original(request)

    server.handler = failing

    with pytest.raises(DiscordRESTError):
        await read_channel(server, blocked)


async def test_without_the_bots_own_id_no_selective_message_reads():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])

    messages = await read_channel(FakeDiscordServer(), blocked, identify=False)

    assert visible_ids(messages) == [BOT_ANSWER, NIA_QUESTION]


async def test_a_full_block_hides_even_the_mention():
    blocked, _api = await privacy_list(user_ids=[KAI], directed_only_user_ids=[KAI])

    messages = await read_channel(FakeDiscordServer(), blocked)

    assert visible_ids(messages) == [BOT_ANSWER, NIA_QUESTION]


async def test_a_reply_keeps_its_marker_only_when_its_parent_reads():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])
    records = discord_records()
    nia = records[NIA_QUESTION]["author"]
    records["810000000000000008"] = {
        **records[NIA_QUESTION],
        "id": "810000000000000008",
        "type": 19,
        "message_reference": {"message_id": ASIDE},
        "referenced_message": records[ASIDE],
        "author": nia,
    }
    records["810000000000000009"] = {
        **records[NIA_QUESTION],
        "id": "810000000000000009",
        "type": 19,
        "message_reference": {"message_id": MENTION},
        "referenced_message": records[MENTION],
        "author": nia,
    }

    messages = await read_channel(FakeDiscordServer(records), blocked)

    by_id = {m.id: m for m in messages if isinstance(m, ChannelMessage)}
    assert by_id["810000000000000008"].reply_to_id is None
    assert by_id["810000000000000009"].reply_to_id == MENTION


async def test_fetching_one_hidden_message_returns_nothing_of_it():
    blocked, _api = await privacy_list(directed_only_user_ids=[KAI])
    discord = FakeDiscordServer().client(blocked)
    await discord.identify()

    hidden = [
        await discord.fetch_message(CHANNEL, message_id, guild_id=GUILD)
        for message_id in (ASIDE, REPLY_TO_NIA, FOLLOW_UP)
    ]
    shown = await discord.fetch_message(CHANNEL, NO_PING_REPLY, guild_id=GUILD)
    await discord.close()

    assert all(isinstance(message, BlockedMessage) for message in hidden)
    assert isinstance(shown, ChannelMessage) and shown.addressed_to_bot
