"""What one guild's saved channel names were cleared by (channel_labels).

A Redis hash of facts that do not change, so a saved name is decided the
same way on every wake and after a restart, whatever Discord answers later:

- ``owner:<thread id>``: the member who started the thread. Its titles, old
  and new, are their words.
- ``name:<channel id>:<name>``: a channel that is not a thread was seen
  with this name, an admin's word.
- ``listed:<name>``: the guild's channel list held this name (never a
  thread's), for a header that gives no id.

No thread title is stored.
"""

from __future__ import annotations

from collections.abc import Iterable

from proactive_agent.keys import cleared_names_key

THREAD_CHANNEL_TYPES = frozenset({10, 11, 12})
_OWNER = "owner:"


def _text(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else value


class ClearedNames:
    def __init__(self, redis, guild_id: str):
        self._redis = redis
        self._guild_id = guild_id
        self._key = cleared_names_key(guild_id)

    async def record(self, channels: Iterable[dict]) -> None:
        """Remember what Discord just said about these channels of the
        guild. A thread with no owner is not remembered."""
        fields: dict[str, str] = {}
        for channel in channels:
            if str(channel.get("guild_id")) != self._guild_id:
                continue
            channel_id = channel.get("id")
            if channel.get("type") in THREAD_CHANNEL_TYPES:
                if channel.get("owner_id") is not None:
                    fields[f"{_OWNER}{channel_id}"] = str(channel["owner_id"])
            elif isinstance(channel.get("name"), str):
                fields[f"name:{channel_id}:{channel['name']}"] = "1"
        await self._write(fields)

    async def record_listed(self, names: Iterable[str]) -> None:
        await self._write({f"listed:{name}": "1" for name in names})

    async def _write(self, fields: dict[str, str]) -> None:
        if fields:
            await self._redis.hset(self._key, mapping=fields)

    async def owners(self, channel_ids: Iterable[str]) -> dict[str, str]:
        """Thread id -> owner id, for those remembered as threads."""
        ids = list(channel_ids)
        values = await self._read([f"{_OWNER}{channel_id}" for channel_id in ids])
        return {
            channel_id: _text(value)
            for channel_id, value in zip(ids, values, strict=True)
            if value is not None
        }

    async def names(self, pairs: Iterable[tuple[str, str]]) -> set[tuple[str, str]]:
        """Those (channel id, name) pairs seen on a channel, not a thread."""
        asked = list(pairs)
        values = await self._read([f"name:{cid}:{name}" for cid, name in asked])
        return {
            pair for pair, value in zip(asked, values, strict=True) if value is not None
        }

    async def listed(self, names: Iterable[str]) -> set[str]:
        asked = list(names)
        values = await self._read([f"listed:{name}" for name in asked])
        return {
            name for name, value in zip(asked, values, strict=True) if value is not None
        }

    async def _read(self, fields: list[str]) -> list:
        return await self._redis.hmget(self._key, fields) if fields else []

    async def forget_member(self, user_id: str) -> None:
        """Drop which threads a member started (a privacy purge)."""
        theirs = [
            field
            async for field, value in self._redis.hscan_iter(
                self._key, match=f"{_OWNER}*"
            )
            if _text(value) == user_id
        ]
        if theirs:
            await self._redis.hdel(self._key, *theirs)
