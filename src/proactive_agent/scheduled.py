"""Private, one-shot reminders. Only the worker holding a guild lease claims."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

from proactive_agent.api import ApplicationAPIError
from proactive_agent.contracts import ScheduledWake
from proactive_agent.optout_gate import names_blocked_user

MAX_DELAY = 31 * 86400
TIME_ERROR = "Give exactly one future time with a UTC offset or a positive delay in seconds, up to 31 days ahead."


def wake_brief(wake: ScheduledWake, now: datetime) -> str:
    stamp = wake.due_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [f"You scheduled this wake for {stamp} in channel {wake.channel_id}."]
    late = now - wake.due_at
    if late > timedelta(minutes=5):
        hours, minutes = divmod(int(late.total_seconds() // 60), 60)
        duration = f"{hours}h {minutes}m" if hours else f"{minutes}m"
        lines.append(
            f"This wake is running {duration} late. Check whether the follow-up still makes sense."
        )
    if wake.attempts > 1:
        lines.append(
            "This is a retry of an interrupted wake. Check what you already did before acting again."
        )
    lines.append(f"Your note to yourself: {wake.note}")
    return "\n".join(lines)


async def schedule_wake(
    ctx, note: str, at: str | None = None, delay_seconds: int | None = None
) -> str:
    """Wake yourself once in this server to check something later, even if no
    one posts. Use an ISO 8601 time with offset (at) or delay_seconds, up to
    31 days. Write a short note to yourself in your own words about what to
    do or check (500 characters max). Never quote or copy members' messages.
    Check list_scheduled_wakes first to avoid duplicates. This sends nothing
    automatically. Reassess when you wake."""
    note = note.strip()
    if not note or len(note) > 500:
        return "Write a note of 1 to 500 characters."
    if names_blocked_user(note, ctx.deps.blocked_users):
        return "Cannot keep a note about someone who opted out."
    if (at is None) == (delay_seconds is None):
        return TIME_ERROR
    payload = {"note": note, "channel_id": ctx.deps.channel_id}
    if at is not None:
        try:
            moment = datetime.fromisoformat(at)
        except ValueError:
            return TIME_ERROR
        now = datetime.now(UTC)
        if moment.tzinfo is None or not now < moment <= now + timedelta(days=31):
            return TIME_ERROR
        payload["at"] = moment.isoformat()
    elif not 0 < delay_seconds <= MAX_DELAY:
        return TIME_ERROR
    else:
        payload["delay_seconds"] = delay_seconds
    try:
        wake = await ctx.deps.api.schedule_wake(ctx.deps.guild_id, payload)
    except ApplicationAPIError as exc:
        return {
            400: TIME_ERROR,
            403: "Cannot keep a note about someone who opted out.",
            409: "This server already has 20 pending wakes. List them and cancel one first.",
        }.get(
            exc.status_code,
            "Could not confirm scheduling. Check list_scheduled_wakes before retrying.",
        )
    return f"Scheduled wake {wake.id} for {wake.due_at.isoformat()}."


async def list_scheduled_wakes(ctx) -> str:
    """List this server's pending one-time wakes, with IDs, times and notes."""
    try:
        rows = await ctx.deps.api.list_scheduled_wakes(ctx.deps.guild_id)
    except ApplicationAPIError:
        return "Cannot list scheduled wakes right now."
    return (
        "\n".join(
            f"{w.id} at {w.due_at.isoformat()} (channel {w.channel_id}): {w.note}"
            for w in rows
            if not names_blocked_user(w.note, ctx.deps.blocked_users)
        )
        or "No pending wakes."
    )


async def cancel_scheduled_wake(ctx, wake_id: str) -> str:
    """Cancel a pending wake in this server by ID from list_scheduled_wakes."""
    try:
        key = UUID(wake_id)
    except ValueError:
        return "Use the wake ID from list_scheduled_wakes."
    try:
        cancelled = await ctx.deps.api.cancel_scheduled_wake(ctx.deps.guild_id, key)
    except ApplicationAPIError:
        return "Could not confirm cancellation. Check list_scheduled_wakes."
    return "Cancelled." if cancelled else "No such pending wake."
