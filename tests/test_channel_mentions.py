"""Channel names in the agent's replies become channel mentions.

The first half is the application's own cases for the same rules
(``tests/bot/utils/test_channel_mentions.py`` there); the two must agree.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from unittest.mock import AsyncMock

import httpx
import pytest
from test_forum_posts import POST, FakeEngine, forum_row, make_runtime, wake_batch

from proactive_agent import runtime as runtime_module
from proactive_agent.channel_mentions import (
    channel_names,
    link_channel_mentions,
    link_parts,
)
from proactive_agent.discord import DiscordREST, DiscordRESTError
from proactive_agent.response_fitting import split_for_discord

CHANNELS = [
    ("jam-chat", 12),
    ("jam-news", 11),
    ("jam-showcase", 14),
    ("jam", 15),
    ("help_1", 16),
    ("Lounge", 17),
    ("général", 18),
    ("testing", 19),
    ("testing", 20),
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Talk in #jam-chat.", "Talk in <#12>."),
        ("#jam-news first, then #jam-showcase", "<#11> first, then <#14>"),
        ("(#jam-chat)", "(<#12>)"),
        ("**#jam-chat**", "**<#12>**"),
        ("_see #jam-chat_", "_see <#12>_"),
        ("#jam-chat- and #help_1", "<#12>- and <#16>"),
        # The whole name, not the start of one.
        ("#jam and #jam-chat and #jam-chatter", "<#15> and <#12> and #jam-chatter"),
        ("#JAM-Chat and #lounge", "<#12> and <#17>"),
        ("#général", "<#18>"),
        ("line one\n#jam-chat\nline three", "line one\n<#12>\nline three"),
    ],
)
def test_a_channel_name_becomes_a_mention(text, expected):
    assert link_channel_mentions(text, CHANNELS) == expected


@pytest.mark.parametrize(
    "text",
    [
        "No channels here.",
        "#no-such-channel",
        # Two channels have this name: which one is meant is not known.
        "#testing",
        "Already linked: <#12>",
        "https://smarter.dev/jam#jam-chat",
        "https://smarter.dev/#jam-chat",
        "issue#jam-chat and C#jam",
        "##jam-chat",
        "&#jam;",
        "`#jam-chat`",
        "```\n#jam-chat\n```",
        "```\n#jam-chat never closed",
        "```\n#jam-chat `never` closed",
        # A span in double backticks, which may hold a single one.
        "``#jam-chat``",
        "``a ` #jam-chat``",
        # A span that runs over a line break.
        "`first line\n#jam-chat`",
        "``first line\n#jam-chat\nlast``",
        # The fragment of a link.
        "https://smarter.dev/search?q=#jam-chat",
        "https://smarter.dev/jam-#jam-chat",
        "https://smarter.dev/a.html?x=(1)#jam-chat",
        "[the page](https://smarter.dev/?q=#jam-chat)",
        "/search?q=#jam-chat and page-#jam-chat",
        "# jam-chat",
        "#",
    ],
)
def test_other_text_is_left_as_written(text):
    assert link_channel_mentions(text, CHANNELS) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("``#jam-chat`` #jam-news", "``#jam-chat`` <#11>"),
        ("#jam `a\n#jam-chat` #jam-news", "<#15> `a\n#jam-chat` <#11>"),
        # A backtick that nothing closes is not code.
        ("it`s #jam-chat", "it`s <#12>"),
        ("`` #jam-chat", "`` <#12>"),
        # Two backticks do not close one.
        ("`a `` #jam-chat` #jam-news", "`a `` #jam-chat` <#11>"),
        (
            "https://smarter.dev/?q=#jam-chat then #jam-chat",
            "https://smarter.dev/?q=#jam-chat then <#12>",
        ),
        ("#jam-chat: https://smarter.dev/#jam", "<#12>: https://smarter.dev/#jam"),
        ("a = #jam-chat", "a = <#12>"),
        ("- #jam-chat", "- <#12>"),
    ],
)
def test_only_the_code_and_the_links_are_kept(text, expected):
    assert link_channel_mentions(text, CHANNELS) == expected


def test_code_is_kept_and_the_text_around_it_is_linked():
    text = "#jam-chat `#jam-chat` #jam-news\n```py\n#jam-news\n```\n#jam"

    assert link_channel_mentions(text, CHANNELS) == (
        "<#12> `#jam-chat` <#11>\n```py\n#jam-news\n```\n<#15>"
    )


def test_a_result_over_the_limit_is_left_as_written():
    text = "#jam-chat " * 3

    assert link_channel_mentions(text, CHANNELS, limit=len(text)) == "<#12> " * 3
    assert link_channel_mentions(text, CHANNELS, limit=17) == text


def test_no_channels_means_no_change():
    assert link_channel_mentions("#jam-chat", []) == "#jam-chat"


# -- A reply split in two -----------------------------------------------------------


def test_each_part_is_linked_and_the_count_stays():
    assert link_parts(["see #jam-chat", "and #jam-news"], CHANNELS) == [
        "see <#12>",
        "and <#11>",
    ]
    assert link_parts([], CHANNELS) == []


def test_a_part_inside_a_code_block_the_part_before_opened_is_code():
    parts = ["#jam ```py\n#jam-chat", "#jam-news\n```\nthen #jam-showcase"]

    assert link_parts(parts, CHANNELS) == [
        "<#15> ```py\n#jam-chat",
        "#jam-news\n```\nthen <#14>",
    ]


def test_a_block_closed_in_its_own_part_does_not_reach_the_next():
    parts = ["```py\n#jam-chat\n```", "#jam-news"]

    assert link_parts(parts, CHANNELS) == ["```py\n#jam-chat\n```", "<#11>"]


def test_a_block_never_closed_keeps_the_next_part_whole():
    parts = ["```py\n#jam-chat", "#jam-news and `#jam`"]

    assert link_parts(parts, CHANNELS) == parts


def test_each_part_is_held_to_the_limit_by_itself():
    long = "#jam-chat " * 3

    assert link_parts(["#jam", long], CHANNELS, limit=17) == ["<#15>", long]
    # Inside a block the limit is the part's, not the part's and the fence's.
    inside = "x\n```\n#jam"
    assert link_parts(["```", inside], CHANNELS, limit=len(inside) + 1) == [
        "```",
        "x\n```\n<#15>",
    ]
    assert link_parts(["```", inside], CHANNELS, limit=len(inside)) == [
        "```",
        inside,
    ]


def test_a_real_split_reply_is_linked_part_by_part():
    reply = "Post in #jam-chat.\n" + "word " * 500 + "\nThen #jam-showcase."
    parts = split_for_discord(reply)
    assert len(parts) == 2

    linked = link_parts(parts, CHANNELS)

    assert linked[0].startswith("Post in <#12>.")
    assert linked[1].endswith("Then <#14>.")
    assert all(len(part) <= 2000 for part in linked)


def test_categories_and_nameless_channels_are_not_mentioned():
    records = [
        {"id": "12", "name": "jam-chat", "type": 0},
        {"id": "13", "name": "Jam", "type": 4},
        {"id": "14", "name": "jam-showcase", "type": 15},
        {"id": "15", "name": None, "type": 0},
    ]

    assert channel_names(records) == [("jam-chat", 12), ("jam-showcase", 14)]


# -- The worker's own posts ---------------------------------------------------------

LISTED = [
    {"id": "12", "name": "jam-chat", "type": 0},
    {"id": "11", "name": "jam-news", "type": 5},
    {"id": "13", "name": "Jam", "type": 4},
]


class ReplyEngine(FakeEngine):
    """Replies in the post with the given text.

    A model run takes time, and other tasks run while it does; this one gives
    them a few turns of the loop.
    """

    def __init__(self, content: str):
        super().__init__(respond_in=(POST,))
        self.content = content

    async def wake(self, **kwargs):
        for _ in range(10):
            await asyncio.sleep(0)
        result = await super().wake(**kwargs)
        return dataclasses.replace(
            result,
            responses=[
                dataclasses.replace(response, content=self.content)
                for response in result.responses
            ],
        )


def replying(content: str, *, listed=LISTED, error=None):
    runtime = make_runtime([forum_row()], engine=ReplyEngine(content))
    runtime.discord.guild_channels = AsyncMock(return_value=listed, side_effect=error)
    return runtime


def sent(runtime) -> list[str]:
    return [call.args[1] for call in runtime.discord.send_message.await_args_list]


async def test_a_reply_names_channels_as_mentions():
    runtime = replying("Ask in #jam-chat, news is in #jam-news. `#jam-chat` #nope")

    await runtime.process(wake_batch(POST))

    assert sent(runtime) == ["Ask in <#12>, news is in <#11>. `#jam-chat` #nope"]
    runtime.discord.guild_channels.assert_awaited_once_with(runtime.guild_id)


async def test_both_parts_of_a_long_reply_are_linked():
    reply = "Post in #jam-chat.\n" + "word " * 500 + "\nThen #jam-news."
    runtime = replying(reply)

    await runtime.process(wake_batch(POST))

    first, second = sent(runtime)
    assert first.startswith("Post in <#12>.")
    assert second.endswith("Then <#11>.")
    recorded = [call.args[2] for call in runtime.journal.record.await_args_list]
    assert recorded == ["response:0:part:0", "response:0:part:1"]


async def test_the_channel_list_is_read_once_for_many_replies():
    runtime = replying("See #jam-chat")

    for _ in range(3):
        await runtime.process(wake_batch(POST))

    assert sent(runtime) == ["See <#12>"] * 3
    assert runtime.discord.guild_channels.await_count == 1


async def test_the_channel_list_is_read_again_when_it_is_old(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(runtime_module.time, "monotonic", lambda: now[0])
    runtime = replying("See #jam-chat and #new-room")

    await runtime.process(wake_batch(POST))
    assert sent(runtime) == ["See <#12> and #new-room"]

    runtime.discord.guild_channels.return_value = [
        *LISTED,
        {"id": "21", "name": "new-room", "type": 0},
    ]
    now[0] += runtime_module.CHANNEL_NAMES_REFRESH_SECONDS - 1
    await runtime.process(wake_batch(POST))
    assert runtime.discord.guild_channels.await_count == 1

    now[0] += 1
    await runtime.process(wake_batch(POST))
    assert runtime.discord.guild_channels.await_count == 2
    assert sent(runtime)[-1] == "See <#12> and <#21>"


async def test_a_reply_is_posted_as_written_when_the_list_cannot_be_read(caplog):
    runtime = replying(
        "See #jam-chat",
        error=DiscordRESTError(403, "GET /guilds/333/channels -> 403 (code 50001)"),
    )

    with caplog.at_level(logging.WARNING, logger="proactive_agent.runtime"):
        await runtime.process(wake_batch(POST))

    assert sent(runtime) == ["See #jam-chat"]
    assert "could not be read (DiscordRESTError)" in caplog.text
    # Not the error's own text, which names the request.
    assert "/guilds/" not in caplog.text


async def test_a_failed_read_is_tried_again_later_and_the_old_list_stays(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(runtime_module.time, "monotonic", lambda: now[0])
    runtime = replying("See #jam-chat")
    await runtime.process(wake_batch(POST))

    runtime.discord.guild_channels.side_effect = DiscordRESTError(503, "down")
    now[0] += runtime_module.CHANNEL_NAMES_REFRESH_SECONDS
    await runtime.process(wake_batch(POST))
    # The read failed; the list from before is still used.
    assert runtime.discord.guild_channels.await_count == 2
    assert sent(runtime)[-1] == "See <#12>"

    now[0] += runtime_module.CHANNEL_NAMES_RETRY_SECONDS - 1
    await runtime.process(wake_batch(POST))
    assert runtime.discord.guild_channels.await_count == 2

    now[0] += 1
    await runtime.process(wake_batch(POST))
    assert runtime.discord.guild_channels.await_count == 3


async def test_a_reply_never_waits_for_the_channel_list():
    release = asyncio.Event()

    async def slow(_guild_id):
        await release.wait()
        return LISTED

    runtime = replying("See #jam-chat")
    runtime.discord.guild_channels = slow

    # Discord has not answered: the reply goes out as written, at once.
    await asyncio.wait_for(runtime.process(wake_batch(POST)), 5)
    assert sent(runtime) == ["See #jam-chat"]

    release.set()
    await runtime.channel_names_read
    await runtime.process(wake_batch(POST))
    assert sent(runtime)[-1] == "See <#12>"


async def test_a_read_that_hangs_is_given_up(monkeypatch):
    monkeypatch.setattr(runtime_module, "CHANNEL_NAMES_TIMEOUT_SECONDS", 0.01)

    async def hang(_guild_id):
        await asyncio.Event().wait()

    runtime = replying("See #jam-chat")
    runtime.discord.guild_channels = hang

    await runtime.process(wake_batch(POST))
    await asyncio.wait_for(runtime.channel_names_read, 5)

    assert runtime.channel_names is None
    assert sent(runtime) == ["See #jam-chat"]


async def test_a_reply_too_long_with_mentions_is_posted_as_written():
    listed = [{"id": "1" * 19, "name": "a", "type": 0}]
    reply = ("#a " * 667).strip()
    assert len(reply) == 2000
    runtime = replying(reply, listed=listed)

    await runtime.process(wake_batch(POST))

    assert sent(runtime) == [reply]


async def test_a_discord_client_without_the_list_still_posts():
    runtime = replying("See #jam-chat")
    del runtime.discord.guild_channels

    await runtime.process(wake_batch(POST))

    assert sent(runtime) == ["See #jam-chat"]


async def test_a_linking_failure_posts_the_reply_as_written(monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    runtime = replying("See #jam-chat")
    await runtime.process(wake_batch(POST))
    monkeypatch.setattr(runtime_module, "link_parts", broken)

    await runtime.process(wake_batch(POST))

    assert sent(runtime) == ["See <#12>", "See #jam-chat"]


async def test_the_client_lists_a_guilds_channels():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=LISTED)

    discord = DiscordREST(
        bot_token="token",
        api_base="https://discord.test/api/v10",
        transport=httpx.MockTransport(handler),
    )
    try:
        listed = await discord.guild_channels("11")
    finally:
        await discord.close()

    assert listed == LISTED
    assert [(r.method, r.url.path) for r in seen] == [
        ("GET", "/api/v10/guilds/11/channels")
    ]
