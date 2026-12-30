"""What one guild's saved channel names were cleared by (channel_labels).

A Redis hash of facts that do not change, so a saved name is decided the
same way on every wake and after a restart, whatever Discord answers later:

- ``owner:<thread id>``: the member who started the thread. Its titles, old
  and new, are their words. A member whose rules hide the title is never
  stored: a thread with no known owner is hidden while any rule is active,
  and a purge stays done.
- ``name:<channel id>:<name>``: a channel that is not a thread was seen
  with this name, an admin's word. An opted-out member's id in it is kept
  as ``[blocked user]``, as saved history shows it.

No thread title is stored. A write that fails is logged and the wake goes
on; what it could not store holds for this instance only.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from redis.exceptions import RedisError

from proactive_agent.keys import cleared_names_key
from proactive_agent.optout_gate import scrub_blocked_ids

logger = logging.getLogger(__name__)

THREAD_CHANNEL_TYPES = frozenset({10, 11, 12})
_OWNER = "owner:"
_BLOCKED = "[blocked user]"


def _text(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else value


class ClearedNames:
    def __init__(self, redis, guild_id: str, blocked_users=None):
        self._redis = redis
        self._guild_id = guild_id
        self._blocked_users = blocked_users
        self._key = cleared_names_key(guild_id)
        self._unsaved: dict[str, str] = {}

    async def record(self, channels: Iterable[dict]) -> None:
        """Remember what Discord just said about these channels of the
        guild. A thread is not remembered when it has no owner or its
        owner's rules hide its title."""
        fields: dict[str, str] = {}
        for channel in channels:
            if str(channel.get("guild_id")) != self._guild_id:
                continue
            channel_id = channel.get("id")
            if channel.get("type") in THREAD_CHANNEL_TYPES:
                owner_id = channel.get("owner_id")
                if owner_id is not None and not self._hides(owner_id, channel_id):
                    fields[f"{_OWNER}{channel_id}"] = str(owner_id)
            elif isinstance(channel.get("name"), str):
                name = scrub_blocked_ids(channel["name"], self._blocked_users)
                fields[f"name:{channel_id}:{name}"] = "1"
        if not fields:
            return
        try:
            await self._redis.hset(self._key, mapping=fields)
        except RedisError as error:
            logger.warning("cleared names write failed: %s", type(error).__name__)
            self._unsaved.update(fields)

    def _hides(self, owner_id, thread_id) -> bool:
        return self._blocked_users is not None and self._blocked_users.hides_message(
            owner_id, thread_id, addressed=False
        )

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
        """Those (channel id, name) pairs seen on a channel, not a thread,
        whether or not an opted-out member's id in the name has since been
        replaced."""
        asked = list(pairs)
        forms = [
            (pair, form)
            for pair in asked
            for form in {pair[1], scrub_blocked_ids(pair[1], self._blocked_users)}
        ]
        values = await self._read([f"name:{pair[0]}:{form}" for pair, form in forms])
        seen = {
            pair
            for (pair, _), value in zip(forms, values, strict=True)
            if value is not None
        }
        for channel_id, name in asked:
            if (channel_id, name) not in seen and _BLOCKED in name:
                # Stored before the member opted out, with their id.
                if name in await self._scrubbed_names(channel_id):
                    seen.add((channel_id, name))
        return seen

    async def _scrubbed_names(self, channel_id: str) -> set[str]:
        prefix = f"name:{channel_id}:"
        return {
            scrub_blocked_ids(_text(field)[len(prefix) :], self._blocked_users)
            async for field, _ in self._redis.hscan_iter(self._key, match=f"{prefix}*")
        }

    async def _read(self, fields: list[str]) -> list:
        if not fields:
            return []
        values = await self._redis.hmget(self._key, fields)
        return [
            self._unsaved.get(field) if value is None else value
            for field, value in zip(fields, values, strict=True)
        ]

    async def forget_member(self, user_id: str) -> None:
        """Drop which threads a member started, and take their id out of
        remembered channel names (a privacy purge)."""
        theirs: list[str] = []
        renamed: dict[str, str] = {}
        async for field, value in self._redis.hscan_iter(self._key):
            field = _text(field)
            if field.startswith(_OWNER):
                if _text(value) == user_id:
                    theirs.append(field)
            elif user_id in field.split(":", 2)[2]:
                theirs.append(field)
                renamed[field.replace(user_id, _BLOCKED)] = "1"
        if renamed:
            await self._redis.hset(self._key, mapping=renamed)
        if theirs:
            await self._redis.hdel(self._key, *theirs)
