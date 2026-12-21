"""Scheduled delivery uses the guild lease and model path without a Redis batch."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
from worker_harness import CHANNEL, GUILD, Guild

from proactive_agent.api import ApplicationAPI, ApplicationAPIError
from proactive_agent.contracts import DueWake, ScheduledWake
from proactive_agent.keys import ownership_key, privacy_lock_key
from proactive_agent.queue import RedisWakeQueue
from proactive_agent.scheduled import (
    MAX_DELAY,
    cancel_scheduled_wake,
    list_scheduled_wakes,
    schedule_wake,
    wake_brief,
)
from proactive_agent.worker import ProactiveWorker

NOW = datetime(2026, 12, 21, 12, tzinfo=UTC)


def reminder(**changes):
    fields = {
        "id": uuid4(),
        "guild_id": GUILD,
        "channel_id": CHANNEL,
        "due_at": NOW,
        "note": "Check build status",
        "attempts": 1,
    }
    return ScheduledWake(**(fields | changes))


def route(wake):
    return DueWake(id=wake.id, guild_id=wake.guild_id, channel_id=wake.channel_id)


def test_late_note_threshold_and_retry():
    wake = reminder()
    for seconds in (299.999, 300, 300.001):
        brief = wake_brief(wake, NOW + timedelta(seconds=seconds))
        assert ("late" in brief) == (seconds > 300)
        assert "2026-12-21 12:00:00 UTC" in brief and wake.note in brief
        assert "retry" not in brief
    brief = wake_brief(reminder(attempts=2), NOW + timedelta(minutes=192))
    assert "3h 12m late" in brief
    assert "retry of an interrupted wake" in brief


async def test_tool_inputs_and_guild_scope():
    row = reminder()
    api = SimpleNamespace(
        schedule_wake=AsyncMock(return_value=row),
        list_scheduled_wakes=AsyncMock(return_value=[row]),
        cancel_scheduled_wake=AsyncMock(return_value=True),
    )
    ctx = SimpleNamespace(
        deps=SimpleNamespace(
            api=api, guild_id=GUILD, channel_id=CHANNEL, blocked_users=None
        )
    )
    for invalid in (
        {},
        {"at": "bad"},
        {"at": "2000-01-01T00:00Z"},
        {"at": "2040-01-01T00:00"},
        {"at": (datetime.now(UTC) + timedelta(days=32)).isoformat()},
        {"at": NOW.isoformat(), "delay_seconds": 5},
        {"delay_seconds": 0},
        {"delay_seconds": MAX_DELAY + 1},
    ):
        assert "31 days" in await schedule_wake(ctx, "check", **invalid)
    assert "500" in await schedule_wake(ctx, "x" * 501, delay_seconds=5)
    api.schedule_wake.assert_not_called()
    assert str(row.id) in await schedule_wake(ctx, "check", delay_seconds=MAX_DELAY)
    api.schedule_wake.assert_awaited_once_with(
        GUILD, {"channel_id": CHANNEL, "note": "check", "delay_seconds": MAX_DELAY}
    )
    assert row.note in await list_scheduled_wakes(ctx)
    assert "Cancelled" in await cancel_scheduled_wake(ctx, str(row.id))
    api.cancel_scheduled_wake.assert_awaited_once_with(GUILD, row.id)
    api.schedule_wake.side_effect = ApplicationAPIError(409, "conflict")
    assert "20 pending" in await schedule_wake(ctx, "check", delay_seconds=5)


async def test_v1_wire_old_web_and_empty_claim():
    row = reminder()
    due = route(row)
    replies = iter(
        [
            (404, {}),
            (200, [due.model_dump(mode="json")]),
            (200, None),
            (200, row.model_dump(mode="json")),
            (200, False),
        ]
    )
    paths = []

    def handle(request):
        status, data = next(replies)
        paths.append(str(request.url))
        return httpx.Response(status, content=json.dumps(data))

    api = ApplicationAPI(
        base_url="https://app.test/api",
        api_key="test",
        transport=httpx.MockTransport(handle),
    )
    try:
        assert await api.due_wakes() == []
        assert await api.due_wakes() == [due]
        assert await api.claim_wake(due) is None
        assert await api.claim_wake(due) == row
        await api.finish_wake(row, success=True)
        assert all("/api/proactive-wakes/v1/" in path for path in paths)
        assert paths[-1].endswith(
            f"/guilds/{GUILD}/{row.id}/finish?attempt=1&success=true"
        )
    finally:
        await api.close()


def worker_for(guild, runtime, api):
    return ProactiveWorker(
        RedisWakeQueue(guild.redis, consumer_name="worker"),
        SimpleNamespace(get=AsyncMock(return_value=runtime)),
        scheduled_api=api,
        blocked_users=guild.blocked,
    )


async def test_startup_catches_up_each_once_across_restart_and_meters_it():
    guild = Guild()
    await guild.redis.set(ownership_key(GUILD), "external")
    rows = [
        reminder(due_at=datetime.now(UTC) - timedelta(hours=2), note=f"Build {i}")
        for i in range(2)
    ]
    pending = {w.id: w for w in rows}
    stop = asyncio.Event()

    async def finish(wake, success):
        assert success
        del pending[wake.id]
        if not pending:
            stop.set()

    api = SimpleNamespace(
        due_wakes=AsyncMock(
            side_effect=lambda after: [
                route(w) for w in pending.values() if w.guild_id > after
            ]
        ),
        claim_wake=AsyncMock(side_effect=lambda due: pending.get(due.id)),
        finish_wake=AsyncMock(side_effect=finish),
    )
    first = await guild.worker()
    try:
        worker = worker_for(guild, first.runtime, api)
        await asyncio.wait_for(worker._scheduled_loop(stop), timeout=5)
        await asyncio.gather(*worker._tasks)
        assert len(first.model_calls) == 2
        for i, call in enumerate(first.model_calls):
            text = str(call[-1].parts)
            assert text.index("NOTIFICATIONS since") < text.index(rows[i].note)
            assert "2h 0m late" in str(call[-1].parts)
        assert len(guild.api.usage_reports) == 2
        for report, row in zip(guild.api.usage_reports, rows, strict=True):
            assert report["wake"]["triggers"] == ["scheduled"]
            assert report["wake"]["wake_id"] == str(row.id)
            assert row.note not in str(report)
    finally:
        await first.stop()

    second = await guild.worker()
    try:
        # A stale poll page racing completion cannot deliver the same IDs.
        await worker_for(guild, second.runtime, api)._run_scheduled(
            GUILD, [route(w) for w in rows], asyncio.Event()
        )
        assert not second.model_calls
    finally:
        await second.stop()


async def test_claim_waits_for_enforcement_ownership_and_purge_and_rechecks_opt_out():
    guild = Guild()
    member = "123456789012345678"
    wake = reminder(note=f"Follow up with <{member}:kai>")
    api = SimpleNamespace(
        claim_wake=AsyncMock(return_value=wake), finish_wake=AsyncMock()
    )

    async def run(runtime=None):
        await worker_for(guild, runtime, api)._run_scheduled(
            GUILD, [route(wake)], asyncio.Event()
        )

    await guild.redis.set(ownership_key(GUILD), "external")
    await run()
    api.claim_wake.assert_not_awaited()
    process = await guild.worker()
    try:
        await guild.redis.set(ownership_key(GUILD), "embedded")
        await run()
        await guild.redis.set(ownership_key(GUILD), "external")
        await guild.redis.set(privacy_lock_key(GUILD), "purging")
        await run()
        api.claim_wake.assert_not_awaited()
        await guild.redis.delete(privacy_lock_key(GUILD))
        await guild.set_list(user_ids=[member])
        await run(process.runtime)
        api.finish_wake.assert_awaited_once_with(wake, success=True)
        assert not process.model_calls
    finally:
        await process.stop()


async def test_failed_dispatch_keeps_lease_for_reclaim_and_never_logs_note(caplog):
    guild = Guild()
    await guild.blocked.refresh()
    await guild.redis.set(ownership_key(GUILD), "external")
    wake = reminder()
    runtime = SimpleNamespace(process=AsyncMock(side_effect=RuntimeError(wake.note)))
    api = SimpleNamespace(
        claim_wake=AsyncMock(return_value=wake), finish_wake=AsyncMock()
    )
    await worker_for(guild, runtime, api)._run_scheduled(
        GUILD, [route(wake)], asyncio.Event()
    )
    api.finish_wake.assert_awaited_once_with(wake, success=False)
    assert wake.note not in caplog.text


async def test_lost_completion_response_only_retries_the_ack():
    guild = Guild()
    await guild.blocked.refresh()
    await guild.redis.set(ownership_key(GUILD), "external")
    wake = reminder()
    runtime = SimpleNamespace(process=AsyncMock())
    api = SimpleNamespace(
        claim_wake=AsyncMock(return_value=wake),
        finish_wake=AsyncMock(side_effect=[ApplicationAPIError(None, "timeout"), None]),
    )
    await worker_for(guild, runtime, api)._run_scheduled(
        GUILD, [route(wake)], asyncio.Event()
    )
    runtime.process.assert_awaited_once()
    assert [c.kwargs["success"] for c in api.finish_wake.await_args_list] == [
        True,
        True,
    ]
