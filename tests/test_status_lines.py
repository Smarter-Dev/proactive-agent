"""Tools' status lines ("Reading <url>", ...) show only in a wake a message
started (#592), driven through the worker's own wake paths."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_queue import envelope, publish_wake
from test_scheduled import reminder, route, worker_for
from test_tool_limit import results, runner_calling
from worker_harness import CHANNEL, GUILD, Guild

from proactive_agent import parity, web_fetch
from proactive_agent.keys import ownership_key

QUOTA = {"remaining": 3, "limit": 5, "granted": True}
TOOLS = {
    "web_search": ({"query": "python news"}, 'Searching the web: "python news"'),
    "web_read": (
        {"url": "https://example.com/a", "instruction": "news"},
        "Reading <https://example.com/a>",
    ),
    "run_code": ({"reason": "Adding it up", "code": "40 + 2"}, "Adding it up"),
    "generate_image": ({"prompt": "a graph"}, "Generating an image…"),
    "report_behavior": (
        {"classification": "spam"},
        "⚠️ Flagged behaviour: spam",
    ),
}
CALLS = [(name, {"channel_id": CHANNEL} | args) for name, (args, _) in TOOLS.items()]
LINES = [f"> -# {line}" for _, line in TOOLS.values()]
POST = "the finished post"


def notification(kind="mention", message_ids=("333",)):
    return envelope(GUILD, body="hello", wakes=True).model_copy(
        update={"channel_id": CHANNEL, "kind": kind, "message_ids": message_ids}
    )


ENABLED = {"kind": "channel_enabled", "message_ids": ()}


async def run_wake(monkeypatch, *notifications):
    """One wake that calls every tool and then posts: a scheduled one when
    there are no notifications. Returns (text sent, files sent, results)."""
    monkeypatch.setattr(parity, "get_credential", lambda _name: None)
    monkeypatch.setattr(
        web_fetch,
        "fetch_via_jina",
        AsyncMock(return_value={"title": "A", "content": "the page"}),
    )
    guild = Guild()
    await guild.redis.set(ownership_key(GUILD), "external")
    guild.api.reserve_search_preview = AsyncMock(return_value=None)
    guild.api.image_quota = AsyncMock(return_value=QUOTA)
    guild.api.reserve_image = AsyncMock(return_value=QUOTA)
    process = await guild.worker()
    try:
        process.discord.send_message = AsyncMock(return_value={"id": "900"})
        process.discord.send_files = AsyncMock(return_value={"id": "901"})
        process.runtime.image_capabilities = SimpleNamespace(
            review=AsyncMock(return_value=SimpleNamespace(approved=True)),
            generate=AsyncMock(return_value=(b"png", "image/png")),
        )
        send = ("send_channel_message", {"channel_id": CHANNEL, "content": POST})
        runner = runner_calling([*CALLS, send])
        process.runtime.engine.agent_runner = runner
        if notifications:
            worker = worker_for(guild, process.runtime, None)
            await worker._queue.initialize()
            for item in notifications:
                await publish_wake(guild.redis, item)
            await worker._run_guild(GUILD, await worker._queue.read_ready(block_ms=1))
        else:
            wake = reminder()
            api = SimpleNamespace(
                claim_wake=AsyncMock(return_value=wake), finish_wake=AsyncMock()
            )
            await worker_for(guild, process.runtime, api)._run_scheduled(
                GUILD, [route(wake)], asyncio.Event()
            )
            api.finish_wake.assert_awaited_once_with(wake, success=True)
        return (
            [call.args[1] for call in process.discord.send_message.await_args_list],
            process.discord.send_files.await_args_list,
            results(runner),
        )
    finally:
        await process.stop()


@pytest.mark.parametrize(
    ("notifications", "shown"),
    [
        ([], False),
        ([ENABLED], False),
        ([{}], True),
        ([{"kind": "watcher_summary"}], True),
        ([ENABLED, {}], True),
    ],
    ids=["scheduled", "channel-enabled", "mention", "watcher", "enabled+mention"],
)
async def test_status_lines_show_only_when_a_message_started_the_wake(
    monkeypatch, notifications, shown
):
    sent, files, answers = await run_wake(
        monkeypatch, *(notification(**fields) for fields in notifications)
    )

    assert [text for text in sent if text.startswith("> -# ")] == (
        LINES if shown else []
    )
    # The agent's own post and image go out either way.
    assert POST in str(sent) + str(files)
    assert len(files) == 1
    # Every tool ran and answered as usual.
    assert [name for name, _ in answers] == [*TOOLS, "send_channel_message"]
    answer = dict(answers)
    assert "not configured" in answer["web_search"]
    assert "the page" in answer["web_read"]
    assert answer["run_code"] == "return value: 42"
    assert "Image generated" in answer["generate_image"]
    assert "spam" in answer["report_behavior"]
