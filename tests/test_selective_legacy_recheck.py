"""Channel reads saved before message ledgers existed, rechecked with Discord.

A saved ``channel_history`` or ``lookup_message`` return without a ledger
shows only each line's author and id. While selective rules apply, the
worker asks Discord for each message of such a return (bounded per wake) and
records what Discord says, so a selective member's real mention and no-ping
reply stay. Anything Discord cannot confirm stays withheld.
"""

from __future__ import annotations

import httpx
from selective_fixture import (
    ALLOWED_TEXTS,
    GUILD,
    HIDDEN_TEXTS,
    KAI,
    MENTION,
    MENTION_TEXT,
    NIA_TEXT,
    NO_PING_TEXT,
    FakeDiscordServer,
    discord_records,
    privacy_list,
    stored_channel_read,
    switch_list,
    tool_return,
)

from proactive_agent.legacy_recheck import recheck_unledgered_reads
from proactive_agent.message_privacy import ledger_from_metadata
from proactive_agent.optout_gate import LEGACY_REMAINDER_WITHHELD, scrub_history


async def recheck(stored, blocked, server=None, **kwargs):
    server = server or FakeDiscordServer()
    discord = server.client(blocked)
    await discord.identify()
    server.requests.clear()
    checked = await recheck_unledgered_reads(
        stored, discord, blocked, guild_id=GUILD, **kwargs
    )
    await discord.close()
    return checked, server


async def legacy_read_then_selective():
    blocked, api = await privacy_list()
    stored = await stored_channel_read(blocked, ledgered=False)
    await switch_list(blocked, api, directed_only_user_ids=[KAI])
    return stored, blocked


async def test_discord_confirms_the_mention_and_the_no_ping_reply():
    stored, blocked = await legacy_read_then_selective()

    checked, _server = await recheck(stored, blocked)
    content = tool_return(scrub_history(checked, blocked))["content"]

    for allowed in ALLOWED_TEXTS:
        assert allowed in content, allowed
    for hidden in HIDDEN_TEXTS:
        assert hidden not in content, hidden
    assert NIA_TEXT in content
    assert ledger_from_metadata(tool_return(checked)["metadata"]) is not None


async def test_the_recheck_does_not_mutate_the_history_it_is_given():
    stored, blocked = await legacy_read_then_selective()
    before = repr(stored)

    await recheck(stored, blocked)

    assert repr(stored) == before


async def test_a_message_discord_no_longer_has_stays_withheld():
    stored, blocked = await legacy_read_then_selective()
    records = discord_records()
    del records[MENTION]

    checked, _server = await recheck(stored, blocked, FakeDiscordServer(records))
    content = tool_return(scrub_history(checked, blocked))["content"]

    assert MENTION_TEXT not in content
    assert NO_PING_TEXT in content


async def test_a_return_needing_more_lookups_than_allowed_stays_withheld():
    stored, blocked = await legacy_read_then_selective()

    checked, server = await recheck(stored, blocked, max_lookups=2)
    content = tool_return(scrub_history(checked, blocked))["content"]

    assert server.requests == []
    for text in ALLOWED_TEXTS:
        assert text not in content
    # Unchecked, a line after kai's first may be part of kai's message.
    assert NIA_TEXT not in content
    assert LEGACY_REMAINDER_WITHHELD in content


async def test_a_discord_failure_leaves_the_return_withheld():
    stored, blocked = await legacy_read_then_selective()

    class FailingServer(FakeDiscordServer):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith(MENTION):
                return httpx.Response(500, json={})
            return super().handler(request)

    checked, _server = await recheck(stored, blocked, FailingServer())
    content = tool_return(scrub_history(checked, blocked))["content"]

    for text in ALLOWED_TEXTS:
        assert text not in content
    assert NIA_TEXT not in content
    assert LEGACY_REMAINDER_WITHHELD in content


async def test_without_selective_rules_discord_is_not_asked():
    blocked, _api = await privacy_list()
    stored = await stored_channel_read(blocked, ledgered=False)

    checked, server = await recheck(stored, blocked)

    assert checked == stored
    assert server.requests == []


async def test_a_return_whose_call_names_no_channel_stays_withheld():
    stored, blocked = await legacy_read_then_selective()
    stored[0]["parts"][0]["args"] = {}

    checked, server = await recheck(stored, blocked)

    assert checked == stored
    assert server.requests == []
