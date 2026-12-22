"""Scheduled delivery uses the guild lease and model path without a Redis batch."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError
from worker_harness import CHANNEL, GUILD, Guild, WorkerDiscord

from proactive_agent.api import ApplicationAPI, ApplicationAPIError
from proactive_agent.contracts import DueWake, ScheduledWake
from proactive_agent.keys import ownership_key, privacy_lock_key
from proactive_agent.queue import RedisWakeQueue
from proactive_agent.runtime import ActionJournal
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
    assert "25 one-time" in await schedule_wake(ctx, "check", delay_seconds=5)


async def test_v1_wire_old_web_and_empty_claim():
    row = reminder()
    due = route(row)
    replies = iter(
        [
            (404, {}),
            (200, [due.model_dump(mode="json")]),
            (200, None),
            (200, row.model_dump(mode="json", exclude_none=True)),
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


@pytest.mark.parametrize("recurring", [True, False])
async def test_lost_completion_response_only_retries_the_ack(caplog, recurring):
    guild = Guild()
    await guild.blocked.refresh()
    await guild.redis.set(ownership_key(GUILD), "external")
    wake = series() if recurring else reminder()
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
    assert [call.args[0].run_id for call in api.finish_wake.await_args_list] == [
        wake.run_id
    ] * 2
    assert "wake failed" not in caplog.text


def series(**changes):
    return reminder(
        **(
            {
                "run_id": uuid4(),
                "first_due_at": NOW - timedelta(days=4),
                "runs_left": 3,
                "repeat_every_seconds": 86400,
            }
            | changes
        )
    )


def test_incomplete_series_rejected_and_final_brief():
    with pytest.raises(ValidationError):
        reminder(run_id=uuid4())
    with pytest.raises(ValidationError):
        reminder(repeat_every_seconds=3600, runs_left=2)
    row = series()
    text = wake_brief(row, NOW)
    assert "86400 seconds" in text and "3 runs left including this one" in text
    assert "last run" not in text
    assert row.first_due_at.isoformat() in text
    assert "member asks" in text and "repeat_count" in text
    with pytest.raises(ValidationError):
        ScheduledWake.model_validate(row.model_dump(exclude={"runs_left"}))
    assert str(row.id) in text and "cancel_scheduled_wake" in text
    last = wake_brief(series(runs_left=1, attempts=2), NOW + timedelta(days=10))
    assert "last run" in last and "late" in last and "retry" in last


@pytest.mark.parametrize("count", [None, 3, 2**63 - 1])
async def test_recurring_tools_wire_and_old_server_rejection(count):
    row = series(runs_left=count)
    due = route(row)
    calls = []
    replies = iter(
        [
            (200, row.model_dump(mode="json")),
            (200, [row.model_dump(mode="json")]),
            (200, [due.model_dump(mode="json")]),
            (200, row.model_dump(mode="json")),
            (200, False),
            (200, True),
            (422, {}),
        ]
    )

    def handle(request):
        calls.append(request)
        status, data = next(replies)
        return httpx.Response(status, content=json.dumps(data))

    api = ApplicationAPI(
        base_url="https://app.test/api",
        api_key="test",
        transport=httpx.MockTransport(handle),
    )
    ctx = SimpleNamespace(
        deps=SimpleNamespace(
            api=api, guild_id=GUILD, channel_id=CHANNEL, blocked_users=None
        )
    )
    options = {"delay_seconds": 10, "repeat_every_seconds": 86400}
    if count is not None:
        options["repeat_count"] = count
    try:
        for bad in [
            {"repeat_count": 2**63},
            {"repeat_count": True},
            {"repeat_count": 1.5},
            {"repeat_count": 0},
            {"repeat_every_seconds": None, "repeat_count": 2},
            {"repeat_every_seconds": 3599},
            {"repeat_every_seconds": MAX_DELAY + 1},
        ]:
            assert "repeat_" in await schedule_wake(ctx, "check", **(options | bad))
        assert not calls
        assert str(row.id) in await schedule_wake(ctx, "check", **options)
        assert json.loads(calls[0].content) == options | {
            "note": "check",
            "channel_id": CHANNEL,
        }
        listing = await list_scheduled_wakes(ctx)
        assert "86400 seconds" in listing and row.first_due_at.isoformat() in listing
        expected = (
            "Continues until cancelled" if count is None else f"{count} runs left"
        )
        assert expected in listing and expected in wake_brief(row, NOW)
        assert row.due_at.isoformat() in listing and str(row.id) in listing
        assert await api.due_wakes() == [due]
        assert await api.claim_wake(due) == row
        assert all(call.url.params["recurring"] == "true" for call in calls[1:])
        await api.finish_wake(row, success=True)
        assert dict(calls[-1].url.params) == {
            "attempt": "1",
            "success": "true",
            "run_id": str(row.run_id),
        }
        assert "Cancelled" in await cancel_scheduled_wake(ctx, str(row.id))
        assert calls[-1].url.path.endswith(str(row.id))
        assert "Older servers" in await schedule_wake(ctx, "check", **options)
        assert len(calls) == 7
    finally:
        await api.close()


async def test_discord_checkpoints_shared_only_within_a_run():
    guild = Guild()
    await guild.blocked.refresh()
    await guild.redis.set(ownership_key(GUILD), "external")
    first = series()
    retry = first.model_copy(update={"attempts": 2})
    second = series(id=first.id, runs_left=2)
    api = SimpleNamespace(
        claim_wake=AsyncMock(side_effect=[first, retry, second]),
        finish_wake=AsyncMock(),
    )
    journal = ActionJournal(guild.redis)
    sent = []

    async def process(batch):
        if not await journal.completed(GUILD, batch.wake_id, "send:0"):
            sent.append(batch.wake_id)
            await journal.record(GUILD, batch.wake_id, "send:0", "message")
        if batch.scheduled is first:
            raise RuntimeError("interrupted after send")

    worker = worker_for(guild, SimpleNamespace(process=process), api)
    for row in (first, retry, second):
        await worker._run_scheduled(GUILD, [route(row)], asyncio.Event())
    assert sent == [str(first.run_id), str(second.run_id)]
    assert [c.kwargs["success"] for c in api.finish_wake.await_args_list] == [
        False,
        True,
        True,
    ]


@pytest.mark.parametrize("blocked", [True, False])
async def test_worker_skips_disabled_channel_and_cancels_on_opt_out(blocked):
    guild = Guild()
    member = "123456789012345678"
    row = series(note=f"Follow up with <{member}:kai>")
    guild.api.cancel_scheduled_wake = AsyncMock(return_value=True)
    api = SimpleNamespace(
        claim_wake=AsyncMock(return_value=row), finish_wake=AsyncMock()
    )
    await guild.redis.set(ownership_key(GUILD), "external")
    process = await guild.worker()
    try:
        if blocked:
            await guild.set_list(user_ids=[member])
        else:
            guild.api.list_enabled_channels = AsyncMock(return_value=[])
        await worker_for(guild, process.runtime, api)._run_scheduled(
            GUILD, [route(row)], asyncio.Event()
        )
        if blocked:
            guild.api.cancel_scheduled_wake.assert_awaited_once_with(GUILD, row.id)
        else:
            guild.api.cancel_scheduled_wake.assert_not_awaited()
        assert not process.model_calls
        api.finish_wake.assert_awaited_once_with(row, success=True)
    finally:
        await process.stop()


@pytest.mark.parametrize("kind", ["once", "open", "counted", "last"])
@pytest.mark.parametrize(
    "outcomes,finishes",
    [
        ((503, 200), (False, True)),
        ((503, 503, 503), (False, False, False)),
        ((404,), (True,)),
        ((403,), (True,)),
        ((408, 200), (False, True)),
        ((429, 200), (False, True)),
        ((httpx.ReadTimeout, 200), (False, True)),
        ((httpx.ConnectError, 200), (False, True)),
    ],
    ids=[
        "recover",
        "exhausted",
        "gone",
        "forbidden",
        "http-timeout",
        "rate-limit",
        "read-timeout",
        "connect",
    ],
)
async def test_scheduled_thread_lookup_attempts(
    kind, outcomes, finishes, monkeypatch, caplog
):
    thread = "731234567890123456"
    member = "841234567890123456"
    note = f"Check the private build result for <{member}:kai>"
    if kind == "once":
        row = reminder(channel_id=thread, note=note)
    else:
        row = series(
            channel_id=thread,
            note=note,
            runs_left={"open": None, "counted": 3, "last": 1}[kind],
        )
    claims = [
        row.model_copy(update={"attempts": i}) for i in range(1, len(outcomes) + 1)
    ]
    api = SimpleNamespace(
        claim_wake=AsyncMock(side_effect=claims), finish_wake=AsyncMock()
    )
    guild = Guild()
    guild.api.get_channel_settings = AsyncMock(return_value=None)
    await guild.redis.set(ownership_key(GUILD), "external")
    original = WorkerDiscord.handler
    lookups = []

    def handler(server, request):
        if request.url.path != f"/api/v10/channels/{thread}":
            return original(server, request)
        lookups.append(outcome)
        if outcome == 200:
            return httpx.Response(
                200,
                json={
                    "id": thread,
                    "type": 11,
                    "parent_id": CHANNEL,
                    "name": "build",
                    "owner_id": member,
                },
            )
        if isinstance(outcome, int):
            return httpx.Response(outcome, json={"message": note, "retry_after": 0})
        raise outcome(note, request=request)

    monkeypatch.setattr(WorkerDiscord, "handler", handler)
    caplog.set_level("INFO")
    process = await guild.worker()
    worker = worker_for(guild, process.runtime, api)
    try:
        for attempt, (outcome, success) in enumerate(
            zip(outcomes, finishes, strict=True), 1
        ):
            # Each dispatch simulates the next claim after lease expiry.
            lookups.clear()
            await worker._run_scheduled(GUILD, [route(row)], asyncio.Event())
            assert lookups == [outcome] * (4 if outcome == 429 else 1)
            assert api.finish_wake.await_count == attempt
            api.finish_wake.assert_awaited_with(claims[attempt - 1], success=success)
            assert len(process.model_calls) == int(outcome == 200)
            assert (thread in process.runtime.thread_parents) == (outcome in (200, 404))
        if not finishes[0]:
            assert "DiscordRESTError" in caplog.text
        assert "private build result" not in caplog.text
        assert member not in caplog.text
    finally:
        await process.stop()
