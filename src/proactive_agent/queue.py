"""Redis Stream consumer with guild isolation and crash-safe pending batches.

Envelopes carry verbatim Discord message text. A wake that finishes, or is
dead-lettered after its last attempt, acknowledges and deletes its stream
entries and deletes its claimed batch at once; a failed attempt with attempts
left keeps both for the retry. A batch expires anyway, the backstop for a wake
that never finishes, :data:`IN_FLIGHT_MAX_MILLISECONDS` after its oldest
envelope was written. The dead-letter stream keeps ids and an error type
rather than envelopes, trimmed to :data:`DEAD_LETTER_RETENTION_MILLISECONDS`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from uuid import UUID, uuid4

from redis.exceptions import ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError

from proactive_agent.contracts import NotificationEnvelope, ScheduledWake
from proactive_agent.keys import (
    DEAD_LETTER_STREAM_KEY,
    FORUM_READY_STREAM_KEY,
    READY_STREAM_KEY,
    attempts_key,
    batch_dropped_key,
    batch_key,
    failure_notice_key,
    forum_pending_dropped_key,
    forum_pending_key,
    forum_wake_stream_key,
    lease_key,
    ownership_key,
    pending_dropped_key,
    pending_key,
    privacy_lock_key,
    wake_stream_key,
)

READY_GROUP = "proactive-agent-workers-v1"
WAKE_GROUP = "proactive-agent-v1"
WAKE_PAYLOAD_FIELD = "payload"

# The privacy notice's bound on message text in flight (IN_FLIGHT_MAX in
# smarter-dev's smarter_dev/shared/retention_policy.py): nothing claimed here
# outlives it, counted from when the envelope was written.
IN_FLIGHT_MAX_MILLISECONDS = 6 * 60 * 60 * 1000
# Dead letters hold no message text, only ids and an error type.
DEAD_LETTER_RETENTION_MILLISECONDS = 48 * 60 * 60 * 1000

_CLAIM_PENDING_LUA = """
if redis.call('EXISTS', KEYS[2]) == 0 then
  if redis.call('EXISTS', KEYS[1]) == 1 then
    redis.call('RENAME', KEYS[1], KEYS[2])
    redis.call('PEXPIRE', KEYS[2], ARGV[1])
  end
  local dropped = redis.call('GET', KEYS[3])
  if dropped then
    redis.call('SET', KEYS[4], dropped, 'PX', ARGV[1])
    redis.call('DEL', KEYS[3])
  end
end
local values = redis.call('LRANGE', KEYS[2], 0, -1)
local dropped = redis.call('GET', KEYS[4]) or '0'
table.insert(values, 1, dropped)
return values
"""

_RELEASE_LEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""

_RENEW_LEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1]
  and redis.call('GET', KEYS[2]) == 'external' then
  return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""

_ACQUIRE_LEASE_LUA = """
if redis.call('GET', KEYS[2]) ~= 'external' then
  return 0
end
if redis.call('EXISTS', KEYS[3]) == 1 then
  return 0
end
return redis.call('SET', KEYS[1], ARGV[1], 'NX', 'EX', ARGV[2]) and 1 or 0
"""

_APPEND_PENDING_LUA = """
local values = redis.call('LRANGE', KEYS[1], 0, -1)
for _, value in ipairs(values) do
  redis.call('RPUSH', KEYS[2], value)
end
if #values > 0 then
  redis.call('DEL', KEYS[1])
  if redis.call('PTTL', KEYS[2]) < 0 then
    redis.call('PEXPIRE', KEYS[2], ARGV[1])
  end
end
local dropped = tonumber(redis.call('GET', KEYS[3]) or '0')
if dropped > 0 then
  redis.call('INCRBY', KEYS[4], dropped)
  redis.call('DEL', KEYS[3])
  if redis.call('PTTL', KEYS[4]) < 0 then
    redis.call('PEXPIRE', KEYS[4], ARGV[1])
  end
end
table.insert(values, 1, tostring(dropped))
return values
"""


def _decode(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _stream_notification(stream_id, fields, forum: bool) -> StreamNotification:
    payload = fields.get(b"payload", fields.get("payload"))
    return StreamNotification(
        stream_id=_decode(stream_id),
        envelope=NotificationEnvelope.model_validate_json(_decode(payload)),
        forum=forum,
    )


# A guild's notifications travel in two lanes: the shared one, and its forum
# posts' (#248), which a worker from before forum support never reads. Each
# lane's wakes are wakes of their own: a batch, its wake id, retry counter,
# checkpoint and claimed context all come from one lane's entries, so an old
# worker finishing the shared lane's part can never strand a forum wake's
# state. This worker runs both lanes, one batch after the other, under the
# one guild lease.
LANES = (False, True)


def _ready_stream(forum: bool) -> str:
    return FORUM_READY_STREAM_KEY if forum else READY_STREAM_KEY


def _wake_stream(guild_id: str, forum: bool) -> str:
    return forum_wake_stream_key(guild_id) if forum else wake_stream_key(guild_id)


def _pending_keys(guild_id: str, wake_id: str, forum: bool) -> tuple[str, ...]:
    """The claim script's keys: the lane's pending list, the wake's batch,
    and their counters. Wake ids are notification ids, unique across lanes,
    so each wake's batch key is its own."""
    return (
        forum_pending_key(guild_id) if forum else pending_key(guild_id),
        batch_key(guild_id, wake_id),
        forum_pending_dropped_key(guild_id) if forum else pending_dropped_key(guild_id),
        batch_dropped_key(guild_id, wake_id),
    )


@dataclass(frozen=True)
class ReadyRecord:
    stream_id: str
    guild_id: str
    # Read from the forum-post ready stream.
    forum: bool = False


@dataclass(frozen=True)
class StreamNotification:
    stream_id: str
    envelope: NotificationEnvelope
    # Read from the guild's forum-post wake stream.
    forum: bool = False


@dataclass
class WakeBatch:
    guild_id: str
    wake_id: str
    ready_ids: list[str]
    waking: list[StreamNotification]
    pending: list[NotificationEnvelope]
    dropped: int
    # A wake of the forum-post lane.
    forum: bool = False

    # Scheduled batches have no Redis entries. Their identity survives a
    # lease expiry for the action journal, while each attempt is billed.
    scheduled: ScheduledWake | None = None

    @property
    def trace_id(self) -> UUID:
        return self.scheduled.id if self.scheduled else self.waking[0].envelope.trace_id

    @property
    def notifications(self) -> tuple[NotificationEnvelope, ...]:
        return (*self.pending, *(item.envelope for item in self.waking))

    @property
    def started_by_message(self) -> bool:
        """Whether a member's message started this wake. A scheduled wake, or
        a channel being switched on, has none behind it. Pending notifications
        only ride along, so they do not count."""
        return any(item.envelope.message_ids for item in self.waking)

    @property
    def passive(self) -> bool:
        return bool(self.waking) and all(item.envelope.passive for item in self.waking)


class GuildLease:
    def __init__(
        self,
        redis_client,
        *,
        guild_id: str,
        token: str,
        ttl_seconds: int,
    ):
        self._redis = redis_client
        self.guild_id = guild_id
        self.token = token
        self.ttl_seconds = ttl_seconds

    async def renew(self) -> bool:
        result = await self._redis.eval(
            _RENEW_LEASE_LUA,
            2,
            lease_key(self.guild_id),
            ownership_key(self.guild_id),
            self.token,
            self.ttl_seconds * 1000,
        )
        return bool(result)

    async def release(self) -> None:
        await self._redis.eval(
            _RELEASE_LEASE_LUA,
            1,
            lease_key(self.guild_id),
            self.token,
        )

    async def __aenter__(self) -> GuildLease:
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self.release()


class RedisWakeQueue:
    """Consume ready signals and guild streams without sharing guild state."""

    def __init__(
        self,
        redis_client,
        *,
        consumer_name: str,
        lease_seconds: int = 180,
        reclaim_idle_seconds: int = 240,
        max_batch_size: int = 20,
    ):
        self._redis = redis_client
        self.consumer_name = consumer_name
        self.lease_seconds = lease_seconds
        self.reclaim_idle_seconds = reclaim_idle_seconds
        self.max_batch_size = max_batch_size
        self._known_guild_groups: set[str] = set()

    async def initialize(self) -> None:
        for forum in LANES:
            await self._ensure_group(_ready_stream(forum), READY_GROUP)

    async def read_ready(self, *, block_ms: int = 30_000) -> tuple[ReadyRecord, ...]:
        try:
            records = await self._redis.xreadgroup(
                READY_GROUP,
                self.consumer_name,
                {_ready_stream(forum): ">" for forum in LANES},
                count=self.max_batch_size,
                block=block_ms,
            )
        except RedisTimeoutError:
            return ()
        ready = []
        for stream, entries in records or ():
            forum = _decode(stream) == FORUM_READY_STREAM_KEY
            for stream_id, fields in entries:
                guild_id = fields.get(b"guild_id", fields.get("guild_id"))
                ready.append(
                    ReadyRecord(
                        stream_id=_decode(stream_id),
                        guild_id=_decode(guild_id),
                        forum=forum,
                    )
                )
        return tuple(ready)

    async def reclaim_ready(self) -> tuple[ReadyRecord, ...]:
        ready = []
        for forum in LANES:
            result = await self._redis.xautoclaim(
                _ready_stream(forum),
                READY_GROUP,
                self.consumer_name,
                self.reclaim_idle_seconds * 1000,
                "0-0",
                count=self.max_batch_size,
            )
            entries = result[1] if result else ()
            ready.extend(
                ReadyRecord(
                    stream_id=_decode(stream_id),
                    guild_id=_decode(fields.get(b"guild_id", fields.get("guild_id"))),
                    forum=forum,
                )
                for stream_id, fields in entries
            )
        return tuple(ready)

    async def acquire_lease(self, guild_id: str) -> GuildLease | None:
        token = uuid4().hex
        acquired = await self._redis.eval(
            _ACQUIRE_LEASE_LUA,
            3,
            lease_key(guild_id),
            ownership_key(guild_id),
            # A purge fencing a bot-owned guild must not be overtaken by a
            # wake if ownership flips to the worker mid-purge.
            privacy_lock_key(guild_id),
            token,
            self.lease_seconds,
        )
        if not acquired:
            return None
        return GuildLease(
            self._redis,
            guild_id=guild_id,
            token=token,
            ttl_seconds=self.lease_seconds,
        )

    async def externally_owned(self, guild_id: str) -> bool:
        value = await self._redis.get(ownership_key(guild_id))
        return _decode(value) == "external" if value is not None else False

    async def discard_embedded_ready(
        self, guild_id: str, ready_records: tuple[ReadyRecord, ...]
    ) -> None:
        """Drain stale external work after ownership returns to the bot."""
        for forum in LANES:
            batch = await self.build_batch(guild_id, ready_records, forum=forum)
            if batch is None:
                await self.acknowledge_ready(
                    tuple(r for r in ready_records if r.forum == forum)
                )
                continue
            if await self.externally_owned(guild_id):
                return
            await self.acknowledge(batch)

    async def build_batch(
        self,
        guild_id: str,
        ready_records: tuple[ReadyRecord, ...],
        *,
        forum: bool = False,
    ) -> WakeBatch | None:
        """The guild's next wake of one lane, from that lane's entries only:
        reclaimed ones first, so a retry names the same wake."""
        await self._ensure_guild_group(guild_id)
        stream = _wake_stream(guild_id, forum)
        claimed = await self._redis.xautoclaim(
            stream,
            WAKE_GROUP,
            self.consumer_name,
            self.reclaim_idle_seconds * 1000,
            "0-0",
            count=self.max_batch_size,
        )
        waking = [
            _stream_notification(stream_id, fields, forum)
            for stream_id, fields in (claimed[1] if claimed else ())
        ]
        waking.extend(await self._read_new(guild_id, forum))
        if not waking:
            return None

        wake_id = str(waking[0].envelope.notification_id)
        keys = _pending_keys(guild_id, wake_id, forum)
        raw_pending = await self._redis.eval(
            _CLAIM_PENDING_LUA, 4, *keys, IN_FLIGHT_MAX_MILLISECONDS
        )
        dropped = int(_decode(raw_pending[0]))
        pending = [
            NotificationEnvelope.model_validate_json(_decode(item))
            for item in raw_pending[1:]
        ]
        await self._expire_with_oldest(keys[1], pending)
        return WakeBatch(
            guild_id=guild_id,
            wake_id=wake_id,
            ready_ids=[r.stream_id for r in ready_records if r.forum == forum],
            waking=waking,
            pending=pending,
            dropped=dropped,
            forum=forum,
        )

    async def _read_new(self, guild_id: str, forum: bool) -> list[StreamNotification]:
        records = await self._redis.xreadgroup(
            WAKE_GROUP,
            self.consumer_name,
            {_wake_stream(guild_id, forum): ">"},
            count=self.max_batch_size,
        )
        return [
            _stream_notification(stream_id, fields, forum)
            for _stream, entries in records or ()
            for stream_id, fields in entries
        ]

    async def drain_midrun(
        self, batch: WakeBatch
    ) -> tuple[tuple[NotificationEnvelope, ...], int]:
        """Attach notifications that arrived in the batch's lane while this
        guild was running; the other lane's wait for their own wake."""
        newly_waking = await self._read_new(batch.guild_id, batch.forum)
        keys = _pending_keys(batch.guild_id, batch.wake_id, batch.forum)
        raw_pending = await self._redis.eval(
            _APPEND_PENDING_LUA, 4, *keys, IN_FLIGHT_MAX_MILLISECONDS
        )
        dropped = int(_decode(raw_pending[0]))
        newly_pending = [
            NotificationEnvelope.model_validate_json(_decode(item))
            for item in raw_pending[1:]
        ]
        await self._expire_with_oldest(keys[1], newly_pending)
        batch.waking.extend(newly_waking)
        batch.pending.extend(newly_pending)
        batch.dropped += dropped
        return (
            (*newly_pending, *(item.envelope for item in newly_waking)),
            dropped,
        )

    async def _expire_with_oldest(self, key: str, envelopes) -> None:
        """Bring the batch's expiry in to its oldest envelope's write plus the
        in-flight bound. Only ever earlier, so a retry cannot extend it."""
        if not envelopes:
            return
        oldest = min(envelope.created_at for envelope in envelopes)
        await self._redis.pexpireat(
            key,
            int(oldest.timestamp() * 1000) + IN_FLIGHT_MAX_MILLISECONDS,
            lt=True,
        )

    async def acknowledge(self, batch: WakeBatch) -> None:
        async with self._redis.pipeline(transaction=True) as pipeline:
            if batch.waking:
                waking_ids = tuple(item.stream_id for item in batch.waking)
                stream = _wake_stream(batch.guild_id, batch.forum)
                pipeline.xack(stream, WAKE_GROUP, *waking_ids)
                pipeline.xdel(stream, *waking_ids)
            if batch.ready_ids:
                ready_stream = _ready_stream(batch.forum)
                pipeline.xack(ready_stream, READY_GROUP, *batch.ready_ids)
                pipeline.xdel(ready_stream, *batch.ready_ids)
            pipeline.delete(
                batch_key(batch.guild_id, batch.wake_id),
                batch_dropped_key(batch.guild_id, batch.wake_id),
                attempts_key(batch.guild_id, batch.wake_id),
            )
            await pipeline.execute()

    async def record_failure(
        self, batch: WakeBatch, *, error: str, max_attempts: int
    ) -> bool:
        """Record a failed wake; dead-letter and ack it at the retry ceiling.

        Returns true when the batch was moved aside and must not be retried.
        The dead letter keeps the notifications' ids, not their envelopes, and
        only the error's type: an exception message, a provider error above
        all, can quote the prompt and so a member's message.
        """
        key = attempts_key(batch.guild_id, batch.wake_id)
        attempts = int(await self._redis.incr(key))
        await self._redis.expire(key, 7 * 24 * 60 * 60)
        if attempts < max_attempts:
            return False
        payload = json.dumps(
            {
                "wake_id": batch.wake_id,
                "dropped": batch.dropped,
                "notifications": [
                    {
                        "notification_id": str(item.notification_id),
                        "channel_id": item.channel_id,
                        "kind": item.kind,
                        "message_ids": list(item.message_ids),
                    }
                    for item in batch.notifications
                ],
            },
            separators=(",", ":"),
        )
        await self.dead_letter(
            guild_id=batch.guild_id,
            stream_id=batch.waking[0].stream_id,
            payload=payload,
            error=error.split(":", 1)[0][:200],
            attempts=attempts,
        )
        await self.acknowledge(batch)
        return True

    async def claim_failure_notice(self, guild_id: str, *, ttl_seconds: int) -> bool:
        """True for the first caller of the window, false for the rest.

        The window opens on the first claim, so one dropped wake speaks and
        anything failing behind it stays quiet until the window expires.
        """
        claimed = await self._redis.set(
            failure_notice_key(guild_id), "1", nx=True, ex=ttl_seconds
        )
        return bool(claimed)

    async def acknowledge_ready(self, records: tuple[ReadyRecord, ...]) -> None:
        for forum in LANES:
            stream_ids = tuple(r.stream_id for r in records if r.forum == forum)
            if stream_ids:
                stream = _ready_stream(forum)
                await self._redis.xack(stream, READY_GROUP, *stream_ids)
                await self._redis.xdel(stream, *stream_ids)

    async def dead_letter(
        self,
        *,
        guild_id: str,
        stream_id: str,
        payload: str,
        error: str,
        attempts: int,
    ) -> None:
        await self._redis.xadd(
            DEAD_LETTER_STREAM_KEY,
            {
                "guild_id": guild_id,
                "source_stream_id": stream_id,
                "payload": payload,
                "error": error,
                "attempts": str(attempts),
            },
            maxlen=10_000,
            approximate=True,
        )
        await self.trim_dead_letters()

    async def trim_dead_letters(self) -> int:
        """Drop dead letters written more than their retention window ago.

        Run on every write and on the worker's timer, so a stream nothing
        writes to any more still ages out. Exact, not approximate: approximate
        trimming spares a quiet stream whose entries sit in one macro node.
        Returns the number dropped.
        """
        return int(
            await self._redis.xtrim(
                DEAD_LETTER_STREAM_KEY,
                minid=f"{int(time.time() * 1000) - DEAD_LETTER_RETENTION_MILLISECONDS}-0",
                approximate=False,
            )
        )

    async def _ensure_guild_group(self, guild_id: str) -> None:
        if guild_id in self._known_guild_groups:
            return
        for forum in LANES:
            await self._ensure_group(_wake_stream(guild_id, forum), WAKE_GROUP)
        self._known_guild_groups.add(guild_id)

    async def _ensure_group(self, stream: str, group: str) -> None:
        try:
            await self._redis.xgroup_create(stream, group, id="0", mkstream=True)
        except ResponseError as error:
            if "BUSYGROUP" not in str(error):
                raise
