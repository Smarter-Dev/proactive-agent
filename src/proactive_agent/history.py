"""Redis-hot, REST-durable guild history with debounced write-behind."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from datetime import datetime

from pydantic import ValidationError

from proactive_agent.contracts import HistorySnapshot
from proactive_agent.errors import exception_trace
from proactive_agent.keys import (
    HISTORY_AGE_INDEX_KEY,
    HISTORY_IDLE_INDEX_KEY,
    KEY_PREFIX,
    history_invalid_key,
    history_key,
    history_meta_key,
    legacy_history_key,
    purge_epoch_key,
)
from proactive_agent.optout_gate import scrub_history

logger = logging.getLogger(__name__)

# Set the v1 snapshot only over an older revision, and never while the
# guild's history-invalid tombstone exists (only a purge's own write may
# replace v1 then). HistorySnapshot JSON puts "revision" before "history",
# so the first match is the snapshot's own field, read without decoding a
# potentially large history in Lua.
# A new history write (ARGV[3] = its epoch seconds, ARGV[4] = the fresh flag)
# restarts the guild's idle clock in KEYS[3] in the same step; a reload that
# only re-caches a stored copy passes ARGV[3] = "" and leaves the clock alone.
# ARGV[5] is the epoch seconds of a wake-shaped write (the wake's own request
# left its prompt in the model's cache) and sets ``warm_at``; "" for any other
# write (the dream's, the idle fold's), which leaves ``warm_at`` where it was.
_CACHE_IF_NEWER_LUA = """
if redis.call('EXISTS', KEYS[2]) == 1 then
  return 0
end
local current = redis.call('GET', KEYS[1])
if current then
  local revision = tonumber(string.match(current, '"revision":(%d+)'))
  if revision and revision >= tonumber(ARGV[2]) then
    return 0
  end
end
redis.call('SET', KEYS[1], ARGV[1])
if ARGV[3] ~= '' then
  redis.call('HSET', KEYS[3], 'written_at', ARGV[3], 'fresh', ARGV[4])
  if ARGV[5] ~= '' then
    redis.call('HSET', KEYS[3], 'warm_at', ARGV[5])
  end
end
return 1
"""

# A privacy purge's own v1 write: unconditional, and the only write that
# clears the tombstone. It is not activity: the idle clock keeps the time of
# the last real write (ARGV[2], read before the write).
_WRITE_PURGED_LUA = """
redis.call('SET', KEYS[1], ARGV[1])
redis.call('DEL', KEYS[2])
redis.call('HSET', KEYS[3], 'written_at', ARGV[2], 'fresh', '0')
return 1
"""

# Postgres wins over a v1 copy that fell behind it: delete v1 only if its
# revision is below the durable one (a newer v1 is left alone).
_DELETE_IF_OLDER_LUA = """
local current = redis.call('GET', KEYS[1])
if not current then
  return 0
end
local revision = tonumber(string.match(current, '"revision":(%d+)'))
if revision and revision < tonumber(ARGV[1]) then
  return redis.call('DEL', KEYS[1])
end
return 0
"""

# The web API refuses a saved history over this many bytes (Skrift's request
# body cap), the envelope around the history included.
SAVE_CAP = 11_534_336
_SAVE_ENVELOPE = 1_000

# A purged history is written this many revisions above both stores, so a
# writer still holding the pre-purge v1 copy can never reach the purged
# Postgres revision: its flushes get 409 and Postgres wins (see flush).
PURGE_REVISION_GAP = 1000

_DELETE_IF_EQUAL_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""


class PartialPurgeError(RuntimeError):
    """Postgres holds the purged history but v1 could not be replaced.

    The message names exactly which stores were touched; it holds no
    content and is used as the purge ack detail.
    """


class HistoryUnavailableError(RuntimeError):
    """The guild's v1 history is tombstoned after a partial purge.

    No wake may run until the purge is retried and clears it.
    """


class StaleHistoryError(RuntimeError):
    """The v1 key already holds this revision or a newer one.

    A writer that lost its guild lease (or ran before a purge) must not
    overwrite what the current owner stored.
    """


def canonical_history(history: list[dict]) -> bytes:
    return json.dumps(
        history,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def over_save_cap(history: list[dict]) -> bool:
    """Whether the web API would refuse to save ``history``."""
    return len(canonical_history(history)) > SAVE_CAP - _SAVE_ENVELOPE


def history_checksum(history: list[dict]) -> str:
    return hashlib.sha256(canonical_history(history)).hexdigest()


def build_snapshot(
    guild_id: str, history: list[dict], *, revision: int
) -> HistorySnapshot:
    return HistorySnapshot(
        guild_id=guild_id,
        revision=revision,
        checksum=history_checksum(history),
        history=history,
    )


def snapshot_is_valid(snapshot: HistorySnapshot) -> bool:
    return snapshot.checksum == history_checksum(snapshot.history)


# What a compaction's note opens with (agent.MEMORY_NOTE_PREFIX; this module
# cannot import agent without a cycle through the usage meter's consumers).
_NOTE_PREFIX = "[COMPACTION MEMORY NOTE"


def _timestamps(value) -> list[float]:
    """Every ``timestamp`` a serialized message carries, as epoch seconds."""
    found: list[float] = []
    if isinstance(value, dict):
        stamp = value.get("timestamp")
        if isinstance(stamp, str):
            try:
                found.append(datetime.fromisoformat(stamp).timestamp())
            except ValueError:
                pass
        for key, child in value.items():
            if key != "timestamp":
                found += _timestamps(child)
    elif isinstance(value, list):
        for child in value:
            found += _timestamps(child)
    return found


def _is_note_message(message: dict) -> bool:
    parts = message.get("parts")
    return (
        isinstance(parts, list)
        and bool(parts)
        and isinstance(parts[0], dict)
        and parts[0].get("part_kind") == "user-prompt"
        and isinstance(parts[0].get("content"), str)
        and parts[0]["content"].startswith(_NOTE_PREFIX)
    )


def oldest_verbatim_at(history: list[dict]) -> float | None:
    """Epoch seconds the oldest verbatim message entered the history.

    Read from the messages' own timestamps, so it needs no bookkeeping: a
    restart cannot lose it, a size compaction's kept tail keeps the times it
    had, and a privacy purge's rewrite carries whatever it kept with its
    times. The memory note pair at the head is not verbatim (it is the agent's
    own summary); None when nothing else is left or no message is dated.
    """
    start = 2 if history and _is_note_message(history[0]) else 0
    for message in history[start:]:
        stamps = _timestamps(message)
        if stamps:
            return min(stamps)
    return None


class HistoryChecksumError(ValueError):
    """The Postgres copy's history does not match its checksum."""


class GuildHistoryRepository:
    """Load Redis first and use the application API as durable fallback."""

    def __init__(self, redis_client, api):
        self._redis = redis_client
        self._api = api

    async def load(self, guild_id: str) -> HistorySnapshot:
        """v1 Redis, then the Postgres recovery copy, then the legacy key.

        The legacy embedded-bot key is never restored once the guild has a
        purge epoch: it may still hold a purged user's raw history.
        """
        snapshot = await self.load_canonical(guild_id)
        if snapshot is not None:
            return snapshot
        if not await self._redis.exists(purge_epoch_key(guild_id)):
            legacy = await self.load_legacy(guild_id)
            if legacy is not None:
                await self.cache(legacy)
                return legacy
        return build_snapshot(guild_id, [], revision=0)

    async def load_canonical(self, guild_id: str) -> HistorySnapshot | None:
        """v1 Redis, else the Postgres copy (cached into v1); never legacy.

        A history-invalid tombstone skips v1: it may hold history a purge
        already removed from Postgres. (The Postgres copy is then not cached:
        only the purge's own write may replace v1.)
        """
        if not await self._redis.exists(history_invalid_key(guild_id)):
            cached = await self._load_redis(guild_id)
            if cached is not None:
                return cached
        durable = await self._api.get_history(guild_id)
        if durable is not None:
            if not snapshot_is_valid(durable):
                raise HistoryChecksumError(
                    f"durable proactive history checksum failed for guild {guild_id}"
                )
            await self.cache(durable)
            return durable
        return None

    async def cache(
        self,
        snapshot: HistorySnapshot,
        *,
        written_at: float | None = None,
        freshly_compacted: bool = False,
        warm_at: float | None = None,
    ) -> bool:
        """Set the v1 key only if it holds an older revision (or nothing).

        Returns False, writing nothing, when the stored revision is equal or
        newer. ``written_at`` marks a new history write: the guild's idle
        clock restarts there (index first, so a failure between the two can
        only make the sweep look sooner). Without it the snapshot is a
        stored copy re-cached; the clock is only started if the guild has
        none. ``warm_at`` (only with ``written_at``) marks the write as
        wake-shaped: the model's cache holds that wake's prompt from then, and
        ``warm_state`` reads it back. A write without it (the dream's, the
        fold's own) restarts the idle clock but not this one.
        """
        if not snapshot_is_valid(snapshot):
            raise ValueError("refusing to cache history with an invalid checksum")
        await self._index_age(snapshot)
        if written_at is not None:
            await self._redis.zadd(
                HISTORY_IDLE_INDEX_KEY, {snapshot.guild_id: written_at}
            )
        else:
            await self._redis.zadd(
                HISTORY_IDLE_INDEX_KEY, {snapshot.guild_id: time.time()}, nx=True
            )
        return bool(
            await self._redis.eval(
                _CACHE_IF_NEWER_LUA,
                3,
                history_key(snapshot.guild_id),
                history_invalid_key(snapshot.guild_id),
                history_meta_key(snapshot.guild_id),
                snapshot.model_dump_json(),
                snapshot.revision,
                "" if written_at is None else repr(written_at),
                "1" if freshly_compacted else "0",
                "" if warm_at is None or written_at is None else repr(warm_at),
            )
        )

    # -- idle clock and age clock (see idle.py) --

    async def _index_age(self, snapshot: HistorySnapshot) -> None:
        """Set the guild's verbatim-age entry from the history about to be
        stored (index first, like the idle clock: a write that then loses the
        revision race can only make the sweep look sooner, and the sweep reads
        the stored history before it acts)."""
        oldest = oldest_verbatim_at(snapshot.history)
        if oldest is None:
            await self._redis.zrem(HISTORY_AGE_INDEX_KEY, snapshot.guild_id)
        else:
            await self._redis.zadd(HISTORY_AGE_INDEX_KEY, {snapshot.guild_id: oldest})

    async def aged_guild_ids(self, *, oldest_before: float) -> list[str]:
        members = await self._redis.zrangebyscore(
            HISTORY_AGE_INDEX_KEY, "-inf", oldest_before
        )
        return [
            member.decode() if isinstance(member, bytes) else member
            for member in members
        ]

    async def age_state(self, guild_id: str) -> float | None:
        return await self._redis.zscore(HISTORY_AGE_INDEX_KEY, guild_id)

    async def set_age(self, guild_id: str, oldest: float | None) -> None:
        if oldest is None:
            await self._redis.zrem(HISTORY_AGE_INDEX_KEY, guild_id)
        else:
            await self._redis.zadd(HISTORY_AGE_INDEX_KEY, {guild_id: oldest})

    async def index_ages(self) -> int:
        """Index the verbatim age of every v1 history the age index does not
        hold (written before it existed, or lost with Redis's own state)."""
        added = 0
        async for key in self._redis.scan_iter(
            match=f"{KEY_PREFIX}:{{guild:*}}:history"
        ):
            key = key.decode() if isinstance(key, bytes) else key
            match = re.search(r"\{guild:([0-9]+)\}", key)
            if (
                not match
                or await self._redis.zscore(HISTORY_AGE_INDEX_KEY, match.group(1))
                is not None
            ):
                continue
            raw = await self._redis.get(key)
            try:
                snapshot = HistorySnapshot.model_validate_json(raw) if raw else None
            except ValidationError:
                continue
            if snapshot is not None:
                await self._index_age(snapshot)
                added += 1
        return added

    async def idle_guild_ids(self, *, written_before: float) -> list[str]:
        members = await self._redis.zrangebyscore(
            HISTORY_IDLE_INDEX_KEY, "-inf", written_before
        )
        return [
            member.decode() if isinstance(member, bytes) else member
            for member in members
        ]

    async def idle_state(self, guild_id: str) -> tuple[float | None, bool]:
        """(epoch of the last history write, fresh flag). The meta hash is
        the authority; a guild without one falls back to its index score."""
        meta = await self._redis.hgetall(history_meta_key(guild_id))
        meta = {
            (key.decode() if isinstance(key, bytes) else key): (
                value.decode() if isinstance(value, bytes) else value
            )
            for key, value in meta.items()
        }
        try:
            written_at = float(meta["written_at"])
        except (KeyError, ValueError):
            written_at = await self._redis.zscore(HISTORY_IDLE_INDEX_KEY, guild_id)
        return written_at, meta.get("fresh") == "1"

    async def warm_state(self, guild_id: str) -> float | None:
        """Epoch of the last wake-shaped write, or None. Only a wake's own
        request leaves the cache an idle fold reads: the dream sends other
        tools and no message breakpoint, so its save is idle-clock only. A
        guild whose meta hash predates this field reads None, which prices the
        fold cold (the safe side)."""
        raw = await self._redis.hget(history_meta_key(guild_id), "warm_at")
        if raw is None:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    async def stored_revision(self, guild_id: str) -> int:
        """The highest revision either store holds, read without parsing the
        history (it may be unreadable)."""
        revision = 0
        raw = await self._redis.get(history_key(guild_id))
        if raw:
            text = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
            match = re.search(r'"revision":(\d+)', text)
            if match:
                revision = int(match.group(1))
        durable = await self._api.get_history(guild_id)
        if durable is not None:
            revision = max(revision, durable.revision)
        return revision

    async def reindex(self, guild_id: str, written_at: float) -> None:
        await self._redis.zadd(HISTORY_IDLE_INDEX_KEY, {guild_id: written_at})

    async def forget_idle(self, guild_id: str) -> None:
        """Leave the idle index until the next history write."""
        await self._redis.zrem(HISTORY_IDLE_INDEX_KEY, guild_id)

    async def index_unindexed(self, *, now: float) -> int:
        """Start the idle clock at ``now`` for v1 histories the index does
        not hold (written before it existed)."""
        added = 0
        async for key in self._redis.scan_iter(
            match=f"{KEY_PREFIX}:{{guild:*}}:history"
        ):
            key = key.decode() if isinstance(key, bytes) else key
            match = re.search(r"\{guild:([0-9]+)\}", key)
            if match:
                added += await self._redis.zadd(
                    HISTORY_IDLE_INDEX_KEY, {match.group(1): now}, nx=True
                )
        return added

    async def _load_redis(self, guild_id: str) -> HistorySnapshot | None:
        raw = await self._redis.get(history_key(guild_id))
        if not raw:
            return None
        try:
            snapshot = HistorySnapshot.model_validate_json(raw)
        except ValidationError:
            logger.warning("invalid Redis proactive history guild=%s", guild_id)
            await self._drop_unreadable(guild_id, raw)
            return None
        if snapshot.guild_id != guild_id or not snapshot_is_valid(snapshot):
            logger.warning("mismatched Redis proactive history guild=%s", guild_id)
            await self._drop_unreadable(guild_id, raw)
            return None
        return snapshot

    async def write_purged(self, snapshot: HistorySnapshot) -> None:
        """The purge's own v1 write: replaces v1 and clears the tombstone."""
        if not snapshot_is_valid(snapshot):
            raise ValueError("refusing to cache history with an invalid checksum")
        # The purge must not extend how long the rest stays verbatim: keep
        # the clock where the last real write left it.
        written_at, _fresh = await self.idle_state(snapshot.guild_id)
        if written_at is None:
            written_at = time.time()
        # Nor may it reset the age: it is read from what the rewrite kept.
        await self._index_age(snapshot)
        await self._redis.zadd(HISTORY_IDLE_INDEX_KEY, {snapshot.guild_id: written_at})
        await self._redis.eval(
            _WRITE_PURGED_LUA,
            3,
            history_key(snapshot.guild_id),
            history_invalid_key(snapshot.guild_id),
            history_meta_key(snapshot.guild_id),
            snapshot.model_dump_json(),
            repr(written_at),
        )

    async def is_invalid(self, guild_id: str) -> bool:
        return bool(await self._redis.exists(history_invalid_key(guild_id)))

    async def tombstone(self, guild_id: str) -> dict | None:
        """The tombstone's value ({} when unreadable), or None if absent."""
        raw = await self._redis.get(history_invalid_key(guild_id))
        if raw is None:
            return None
        try:
            value = json.loads(raw)
        except (TypeError, UnicodeDecodeError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    async def recover_tombstone(self, guild_id: str) -> bool:
        """Restore v1 from the Postgres copy and clear the tombstone.

        A tombstone means Postgres was rewritten by a purge while v1 could not
        be replaced, so the Postgres copy is already the purged one; recovery
        needs neither the purge run nor the block list. It happens only when
        Postgres holds at least the tombstone's revision (or, for a tombstone
        without one, more than v1). The caller holds the guild's fence.
        Returns True when the tombstone is gone afterwards.
        """
        value = await self.tombstone(guild_id)
        if value is None:
            return True
        durable = await self._api.get_history(guild_id)
        if durable is None or not snapshot_is_valid(durable):
            return False
        purged_revision = value.get("revision")
        if isinstance(purged_revision, int):
            if durable.revision < purged_revision:
                return False
        else:
            raw = await self._redis.get(history_key(guild_id))
            match = re.search(rb'"revision":([0-9]+)', raw) if raw else None
            if match and durable.revision <= int(match.group(1)):
                return False
        await self.write_purged(durable)
        return True

    async def forget_legacy(self, guild_id: str) -> None:
        await self._redis.delete(legacy_history_key(guild_id))

    async def forget(self, guild_id: str) -> None:
        """Delete the v1 key so the next load reads the Postgres copy."""
        await self._redis.delete(history_key(guild_id))

    async def forget_if_older(self, guild_id: str, revision: int) -> bool:
        """Delete v1 if it holds a revision below ``revision``."""
        return bool(
            await self._redis.eval(
                _DELETE_IF_OLDER_LUA, 1, history_key(guild_id), revision
            )
        )

    async def invalidate(self, guild_id: str, tombstone: dict | None = None) -> bool:
        """Best effort: mark v1 unreadable until the purge's own write.

        The value names the purge run and request (never the target) so the
        web can list outstanding tombstones; the key has no TTL.
        """
        tombstone = tombstone or {}
        value = json.dumps(
            {
                "run_id": tombstone.get("run_id", ""),
                "request_id": tombstone.get("request_id", ""),
                **(
                    {"revision": tombstone["revision"]}
                    if "revision" in tombstone
                    else {}
                ),
            }
        )
        try:
            await self._redis.set(history_invalid_key(guild_id), value)
        except Exception as error:
            logger.error(
                "proactive history tombstone failed guild=%s type=%s",
                guild_id,
                type(error).__name__,
            )
            return False
        return True

    async def _drop_unreadable(self, guild_id: str, raw) -> None:
        # An unreadable snapshot's revision would otherwise block caching
        # the Postgres copy that replaces it.
        await self._redis.eval(_DELETE_IF_EQUAL_LUA, 1, history_key(guild_id), raw)

    async def load_legacy(self, guild_id: str) -> HistorySnapshot | None:
        """The pre-split embedded bot's history key, as a revision-1 snapshot."""
        state, snapshot = await self.legacy_state(guild_id)
        return snapshot

    async def legacy_state(self, guild_id: str) -> tuple[str, HistorySnapshot | None]:
        """("absent" | "unreadable" | "ok", snapshot) for the legacy key."""
        raw = await self._redis.get(legacy_history_key(guild_id))
        if not raw:
            return "absent", None
        try:
            history = json.loads(raw)
        except (TypeError, UnicodeDecodeError, json.JSONDecodeError):
            return "unreadable", None
        if not isinstance(history, list) or not all(
            isinstance(item, dict) for item in history
        ):
            return "unreadable", None
        return "ok", build_snapshot(guild_id, history, revision=1)


class DebouncedHistoryWriter:
    """Cache every revision immediately and persist only the newest dirty one."""

    def __init__(
        self,
        repository: GuildHistoryRepository,
        api,
        *,
        debounce_seconds: float = 5,
        retry_base_seconds: float = 1,
        blocked_users=None,
    ):
        # Anything with is_blocked(user_id); every save blanks those users'
        # transcript lines and ids first. None blocks nobody (tests/evals).
        self._blocked_users = blocked_users
        self._repository = repository
        self._api = api
        self._debounce_seconds = debounce_seconds
        self._retry_base_seconds = retry_base_seconds
        self._dirty: dict[str, HistorySnapshot] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._closed = False
        self._refused_as_too_large: set[str] = set()

    def was_refused_as_too_large(self, guild_id: str) -> bool:
        """As ``take_refused_as_too_large``, leaving it for the next wake."""
        return guild_id in self._refused_as_too_large

    def take_refused_as_too_large(self, guild_id: str) -> bool:
        """Whether a save was refused as too large since this was last asked."""
        refused = guild_id in self._refused_as_too_large
        self._refused_as_too_large.discard(guild_id)
        return refused

    async def save(
        self,
        *,
        guild_id: str,
        history: list[dict],
        previous_revision: int,
        freshly_compacted: bool = False,
        wake_shaped: bool = False,
    ) -> HistorySnapshot:
        """``wake_shaped`` is for a wake's own save only: it is what the idle
        fold prices as warm from. The dream's and the fold's saves leave it
        off, so a fold after them is priced cold."""
        if self._closed:
            raise RuntimeError("history writer is closed")
        history = scrub_history(history, self._blocked_users)
        snapshot = build_snapshot(guild_id, history, revision=previous_revision + 1)
        now = time.time()
        if not await self._repository.cache(
            snapshot,
            written_at=now,
            freshly_compacted=freshly_compacted,
            warm_at=now if wake_shaped else None,
        ):
            raise StaleHistoryError(
                f"proactive history revision {snapshot.revision} is stale "
                f"for guild {guild_id}"
            )
        current = self._dirty.get(guild_id)
        if current is None or snapshot.revision >= current.revision:
            self._dirty[guild_id] = snapshot
        task = self._tasks.get(guild_id)
        if task is not None:
            task.cancel()
        self._tasks[guild_id] = asyncio.create_task(self._flush_after_delay(guild_id))
        return snapshot

    def discard(self, guild_id: str) -> HistorySnapshot | None:
        """Drop the guild's dirty copy and pending flush without writing it.

        A purge calls this first: the dirty copy may hold the purged user's
        words and must never reach Postgres afterwards. Returns the copy so
        a failed purge can put it back.
        """
        task = self._tasks.pop(guild_id, None)
        if task is not None:
            task.cancel()
        return self._dirty.pop(guild_id, None)

    def restore(self, snapshot: HistorySnapshot | None) -> None:
        """Put back a dirty copy taken by discard() when a purge failed."""
        if snapshot is None or self._closed:
            return
        current = self._dirty.get(snapshot.guild_id)
        if current is not None and current.revision >= snapshot.revision:
            return
        self._dirty[snapshot.guild_id] = snapshot
        task = self._tasks.get(snapshot.guild_id)
        if task is not None:
            task.cancel()
        self._tasks[snapshot.guild_id] = asyncio.create_task(
            self._flush_after_delay(snapshot.guild_id)
        )

    async def replace_purged(
        self,
        guild_id: str,
        history: list[dict],
        *,
        previous_revision: int,
        tombstone: dict | None = None,
    ) -> tuple[HistorySnapshot, bool]:
        """Synchronously replace the guild's history after a privacy purge.

        Any dirty copy is discarded, the Postgres recovery copy is written
        first at a revision above both stores, then the v1 Redis key.
        - The PUT fails: nothing was written; the error propagates.
        - The PUT hits 409 (a stale flush landed after the revision read):
          the revision is read again and the PUT retried once.
        - The v1 SET fails after the PUT: the v1 key is deleted so loads
          fall back to the purged Postgres copy. If that delete fails too,
          a history-invalid tombstone is set (loads skip v1, every other
          v1 write is refused) and PartialPurgeError is raised.
        Returns the snapshot and whether v1 now holds it.
        """
        self.discard(guild_id)
        for attempt in range(2):
            durable = await self._api.get_history(guild_id)
            revision = (
                max(previous_revision, durable.revision if durable else 0)
                + PURGE_REVISION_GAP
            )
            snapshot = build_snapshot(guild_id, history, revision=revision)
            try:
                await self._api.put_history(snapshot)
            except Exception as error:
                if getattr(error, "status_code", None) == 409 and attempt == 0:
                    logger.warning(
                        "proactive purged history conflicted, retrying guild=%s",
                        guild_id,
                    )
                    continue
                raise
            break
        self._refused_as_too_large.discard(guild_id)
        try:
            await self._repository.write_purged(snapshot)
            cached = True
        except Exception as error:
            logger.warning(
                "proactive purged history cache failed guild=%s type=%s",
                guild_id,
                type(error).__name__,
            )
            cached = False
        if not cached:
            try:
                await self._repository.forget(guild_id)
            except Exception as error:
                logger.error(
                    "proactive purged history v1 delete failed guild=%s type=%s",
                    guild_id,
                    type(error).__name__,
                )
                tombstoned = await self._repository.invalidate(
                    guild_id, {**(tombstone or {}), "revision": snapshot.revision}
                )
                raise PartialPurgeError(
                    "postgres:purged v1:unpurged "
                    + ("v1:tombstoned" if tombstoned else "v1:not-tombstoned")
                ) from error
            logger.warning(
                "proactive purged history left only in Postgres guild=%s", guild_id
            )
        return snapshot, cached

    async def flush(self, guild_id: str) -> None:
        attempt = 0
        while snapshot := self._dirty.get(guild_id):
            try:
                await self._api.put_history(snapshot)
            except Exception as error:
                if getattr(error, "status_code", None) == 409:
                    # Postgres already holds a newer or conflicting revision
                    # (a purge). Retrying can never succeed, and a v1 copy
                    # below the durable revision is stale: Postgres wins, so
                    # v1 is deleted and the next wake reloads from Postgres.
                    logger.warning(
                        "proactive history flush superseded guild=%s revision=%d",
                        guild_id,
                        snapshot.revision,
                    )
                    await self._postgres_wins(guild_id)
                    latest = self._dirty.get(guild_id)
                    if latest is not None and latest.revision == snapshot.revision:
                        self._dirty.pop(guild_id, None)
                    continue
                if getattr(error, "status_code", None) == 413:
                    # The same body can never be accepted. v1 keeps it, the
                    # next wake folds, and that save is tried as usual.
                    logger.error(
                        "proactive history too large to save guild=%s "
                        "revision=%d bytes=%d",
                        guild_id,
                        snapshot.revision,
                        len(canonical_history(snapshot.history)),
                    )
                    self._refused_as_too_large.add(guild_id)
                    latest = self._dirty.get(guild_id)
                    if latest is not None and latest.revision == snapshot.revision:
                        self._dirty.pop(guild_id, None)
                    continue
                attempt += 1
                # The snapshot is the agent's history, members' messages
                # included, and an API error can echo the body it was sent.
                logger.error(
                    "proactive history flush failed guild=%s revision=%d\n%s",
                    guild_id,
                    snapshot.revision,
                    exception_trace(error),
                )
                await asyncio.sleep(
                    min(60, self._retry_base_seconds * (2 ** (attempt - 1)))
                )
                continue
            latest = self._dirty.get(guild_id)
            if latest is not None and latest.revision == snapshot.revision:
                self._dirty.pop(guild_id, None)
            attempt = 0

    async def _postgres_wins(self, guild_id: str) -> None:
        try:
            durable = await self._api.get_history(guild_id)
            if durable is not None and await self._repository.forget_if_older(
                guild_id, durable.revision
            ):
                logger.warning(
                    "proactive v1 history behind postgres, dropped guild=%s",
                    guild_id,
                )
        except Exception as error:
            logger.warning(
                "proactive history postgres check failed guild=%s type=%s",
                guild_id,
                type(error).__name__,
            )

    async def close(self, *, timeout: float = 10) -> None:
        self._closed = True
        for task in self._tasks.values():
            task.cancel()
        self._tasks.clear()
        if not self._dirty:
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(*(self.flush(guild_id) for guild_id in self._dirty)),
                timeout=timeout,
            )
        except TimeoutError:
            logger.error(
                "proactive history shutdown flush timed out; Redis retains dirty guilds=%s",
                sorted(self._dirty),
            )

    async def _flush_after_delay(self, guild_id: str) -> None:
        try:
            await asyncio.sleep(self._debounce_seconds)
            await self.flush(guild_id)
        except asyncio.CancelledError:
            return
        finally:
            current = asyncio.current_task()
            if self._tasks.get(guild_id) is current:
                self._tasks.pop(guild_id, None)
