"""Idle compaction: no verbatim message outlives a quiet guild by long.

Two bounds, both ending with the history as its memory note alone:

- **Idle.** Once a guild's history has not been written for ``IDLE_WINDOW``
  (the cache's 1-hour TTL less a margin: 55 minutes), it is folded while the
  last wake's cache still holds it, so the fold reads the history instead of
  billing it as new input (``agent.wake_shaped_summary``). A fold that would
  cost more than it saves (``fold_cost.fold_pays_estimated``, which allows for
  the size estimate running high) is skipped: the history
  stays verbatim, its idle clock stops until the next write, and the next
  idle hour sees it with whatever the wakes since added. At the size of the
  histories production has (6-10k tokens) a fold costs more than it saves
  (#532: output is 3.6-4.3k tokens, not 700), so the idle fold is rare and
  the age bound below is what ends most histories; verbatim text still lasts
  at most 24 hours either way. Priced warm only from a wake's own save.
- **Age.** No verbatim message stays in the history past
  ``MAX_VERBATIM_AGE`` (24 hours), however busy the guild. The sweep folds a
  history whose oldest verbatim message is ``AGE_MARGIN`` short of that,
  whatever the fold costs. The age is read from the messages' own
  timestamps (``history.oldest_verbatim_at``) and indexed in
  ``keys.HISTORY_AGE_INDEX_KEY``, so a restart, a size compaction's kept
  tail or a privacy purge's rewrite cannot move it. One history serves a
  guild's every channel and thread, so one clock covers them all.

For either bound:

- a history flagged fresh (a wake stored its compaction, note + kept tail,
  and nothing since) drops the tail, with no model call;
- any other history is folded whole by the agent's own model;
- a summary that fails still drops the verbatim text: the note the history
  already had, or a line saying the rest was dropped.

It runs as a worker service, whether or not any wake comes, every
``SWEEP_TICK``. The idle clock is the ``written_at`` the history write
stores beside the v1 key (``keys.history_meta_key``), indexed in
``keys.HISTORY_IDLE_INDEX_KEY``; both live in Redis, so a restart resumes it.
v1 histories written before the indexes existed start the idle clock at the
service's first pass and the age clock from their content. A privacy purge's
rewrite keeps the idle clock where it was. A history that no longer parses is
replaced at the idle point by a note that it was dropped.

A fold's tokens are billed like a wake's: one usage report under the agent
model (operation ``agent``), with its own ``idle-`` wake id.

The fold is written like a wake's: v1 at once (a new revision, so every
replica's in-RAM copy is reloaded before its next wake) and Postgres through
the debounced writer. The guild is fenced like a purge fences it: the guild
lease when the worker owns the guild, else the privacy lock; a fence that is
busy is retried on the next tick.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter

from proactive_agent.agent import (
    ZERO_USAGE,
    add_usage,
    estimated_history_tokens,
    is_summary_only,
    leading_note_pair,
    memory_note_pair,
    purge_agent_history,
)
from proactive_agent.errors import exception_trace
from proactive_agent.fold_cost import (
    ESTIMATE_RATIO_FLOOR,
    break_even_estimated_tokens,
    fold_pays_estimated,
)
from proactive_agent.history import HistoryChecksumError, oldest_verbatim_at
from proactive_agent.keys import lease_key, privacy_lock_key
from proactive_agent.models import ANTHROPIC_CACHE_TTL_SECONDS
from proactive_agent.purge import PrivacyLock
from proactive_agent.summary_history import summary_history
from proactive_agent.usage_meter import wake_meter

logger = logging.getLogger(__name__)

# The fold has to land inside the cache it reads. The cache of a wake's last
# request lives ANTHROPIC_CACHE_TTL_SECONDS from that request, and a history
# write follows it by up to a wake's last tool call and a debounce: five
# minutes of margin, and a sweep tick, keep the fold well inside.
CACHE_MARGIN = timedelta(minutes=5)
IDLE_WINDOW = timedelta(seconds=ANTHROPIC_CACHE_TTL_SECONDS) - CACHE_MARGIN
# Past this much time since the last wake-shaped write the cache cannot be
# trusted to hold the history (the worker was down, or the fence busy for
# long): the fold is sent cold. Only a wake's own save counts: the dream's
# request sends other tools and no message breakpoint, so a fold after it
# finds nothing to read, and a fold sent warm into a miss writes everything
# at the write price, which is worse than cold (#532, both misses in
# production).
WARM_FOR = timedelta(seconds=ANTHROPIC_CACHE_TTL_SECONDS) - timedelta(minutes=2)
# The longest a verbatim message may stay, and how long before that the sweep
# folds it. The fold is the normal path; smarter-dev's hourly retention sweep
# is the backstop for a row the worker has not folded (it scrubs the Postgres
# copy of a history whose oldest verbatim message is POSTGRES_SCRUB_AT old).
# The two must leave room: the worker folds at 21 h (a fold takes up to
# SUMMARY_TIMEOUT_SECONDS, a busy fence several ticks, the debounce 5 s), the
# scrub waits until 21 h 45 min so it does not race a fold in progress, and
# the scrub itself lands at most two cron periods (one run may be skipped)
# plus the Job's whole life after that: 21:45 + 2 h + 10 min = 23:55, under
# 24 h. The CronJob's activeDeadlineSeconds (600) enforces the 10 minutes. A
# test pins the arithmetic; smarter-dev's retention_policy.py carries the
# same numbers.
MAX_VERBATIM_AGE = timedelta(hours=24)
AGE_MARGIN = timedelta(hours=3)
AGE_FOLD_AT = MAX_VERBATIM_AGE - AGE_MARGIN
POSTGRES_SCRUB_AT = timedelta(hours=21, minutes=45)
SWEEP_TICK = timedelta(minutes=1)
SUMMARY_TIMEOUT_SECONDS = 120
FENCE_SECONDS = 600
UNSUMMARIZED_NOTE = (
    "[Earlier history could not be summarized when it went idle and was dropped.]"
)
UNREADABLE_NOTE = (
    "[Earlier history could not be read when it went idle and was dropped.]"
)


async def renew_fence(fence) -> None:
    # Losing the fence mid-fold is caught by the revision check on save.
    while True:
        await asyncio.sleep(min(5, max(1, fence.ttl_seconds / 3)))
        if not await fence.renew():
            return


async def try_fence(redis_client, queue, guild_id: str):
    """The guild lease when the worker owns the guild, else the privacy lock;
    None while either is busy."""
    if await queue.externally_owned(guild_id):
        return await queue.acquire_lease(guild_id)
    token = uuid4().hex
    if not await redis_client.set(
        privacy_lock_key(guild_id), token, nx=True, ex=FENCE_SECONDS
    ):
        return None
    fence = PrivacyLock(
        redis_client, guild_id=guild_id, token=token, ttl_seconds=FENCE_SECONDS
    )
    if await redis_client.exists(lease_key(guild_id)):
        # Ownership just moved to the bot while a worker wake still runs.
        await fence.release()
        return None
    return fence


class IdleHistoryCompactor:
    """Worker service (``run(stop)``) folding idle guild histories."""

    def __init__(
        self,
        redis_client,
        queue,
        repository,
        writer,
        *,
        summarize: Callable[
            [str, list[ModelMessage], bool], Awaitable[tuple[str, dict]]
        ],
        api,
        model_id: str,
        discord,
        clock: Callable[[], float] = time.time,
        tick_seconds: float = SWEEP_TICK.total_seconds(),
        blocked_users=None,
    ):
        self._redis = redis_client
        self._queue = queue
        self._repository = repository
        self._writer = writer
        self._summarize = summarize
        self._api = api
        self._discord = discord
        self._model_id = model_id
        self._clock = clock
        self._tick_seconds = tick_seconds
        self._blocked_users = blocked_users
        self._detail: dict[str, str] = {}

    async def run(self, stop: asyncio.Event) -> None:
        await self._repository.index_unindexed(now=self._clock())
        await self._repository.index_ages()
        while not stop.is_set():
            await self.sweep_once()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._tick_seconds)
            except TimeoutError:
                pass

    async def sweep_once(self) -> dict[str, str]:
        if self._blocked_users is not None and not self._blocked_users.enforcing:
            # No list yet, so nobody would be scrubbed from the fold (#100).
            # The next tick tries again.
            logger.info("proactive idle compaction deferred: blocked users not loaded")
            return {}
        now = self._clock()
        due = await self._repository.idle_guild_ids(
            written_before=now - IDLE_WINDOW.total_seconds()
        )
        due += [
            guild_id
            for guild_id in await self._repository.aged_guild_ids(
                oldest_before=now - AGE_FOLD_AT.total_seconds()
            )
            if guild_id not in due
        ]
        outcomes: dict[str, str] = {}
        self._detail.clear()
        for guild_id in due:
            try:
                outcomes[guild_id] = await self.compact_guild(guild_id)
            except Exception as error:
                # Types and frames only: a model error can quote the history.
                logger.error(
                    "proactive idle compaction failed guild=%s\n%s",
                    guild_id,
                    exception_trace(error),
                )
                continue
            # Numbers only, so the ratio and the cost constants can be checked
            # from the log (#532): the gate's estimate, what it priced, the
            # break-even it compared with, warm or cold, its decision, and
            # what the fold really used.
            logger.info(
                "proactive idle compaction guild=%s outcome=%s%s",
                guild_id,
                outcomes[guild_id],
                self._detail.pop(guild_id, ""),
            )
        return outcomes

    async def compact_guild(self, guild_id: str) -> str:
        fence = await self._try_fence(guild_id)
        if fence is None:
            return "fence busy"
        renew = asyncio.create_task(self._renew(fence))
        try:
            return await self._compact_fenced(guild_id)
        finally:
            renew.cancel()
            await asyncio.gather(renew, return_exceptions=True)
            await fence.release()

    @staticmethod
    async def _renew(fence) -> None:
        await renew_fence(fence)

    async def _try_fence(self, guild_id: str):
        return await try_fence(self._redis, self._queue, guild_id)

    async def _compact_fenced(self, guild_id: str) -> str:
        if await self._repository.is_invalid(guild_id):
            # A purge left v1 tombstoned; it is retried and rewrites history.
            return "tombstoned"
        written_at, fresh = await self._repository.idle_state(guild_id)
        now = self._clock()
        idle = (
            written_at is not None and now - written_at >= IDLE_WINDOW.total_seconds()
        )
        age_cutoff = now - AGE_FOLD_AT.total_seconds()
        indexed_age = await self._repository.age_state(guild_id)
        if not idle and not (indexed_age is not None and indexed_age <= age_cutoff):
            if written_at is None:
                await self._repository.forget_idle(guild_id)
                return "not indexed"
            await self._repository.reindex(guild_id, written_at)
            return "written since"
        try:
            snapshot = await self._repository.load_canonical(guild_id)
            if snapshot is None or not snapshot.history:
                await self._repository.forget_idle(guild_id)
                await self._repository.set_age(guild_id, None)
                return "empty"
            # The age is read from what is stored, not trusted from the index.
            oldest = oldest_verbatim_at(snapshot.history)
            # The summariser never reads someone who opted out (#100).
            history, changed = await summary_history(
                snapshot.history,
                discord=self._discord,
                redis=self._redis,
                blocked_users=self._blocked_users,
                guild_id=guild_id,
            )
        except (HistoryChecksumError, ValidationError):
            return await self._replace_unreadable(guild_id)
        aged = oldest is not None and oldest <= age_cutoff
        if not aged:
            await self._repository.set_age(guild_id, oldest)
            if not idle:
                if written_at is not None:
                    await self._repository.reindex(guild_id, written_at)
                return "written since"
        if is_summary_only(history):
            await self._repository.forget_idle(guild_id)
            await self._repository.set_age(guild_id, None)
            return "already summary only"
        note_pair = leading_note_pair(history) if fresh else None
        if note_pair is not None:
            compacted, outcome = note_pair, "tail dropped"
        else:
            # Warm only from a wake's own save (the dream's does not count),
            # and only while the history is still as that wake sent it.
            warm_at = await self._repository.warm_state(guild_id)
            warm = (
                not changed
                and warm_at is not None
                and now - warm_at < WARM_FOR.total_seconds()
            )
            estimate = estimated_history_tokens(history)
            pays = fold_pays_estimated(estimate, warm=warm)
            gate = (
                f" estimate={estimate} priced={int(estimate * ESTIMATE_RATIO_FLOOR)}"
                f" break_even={break_even_estimated_tokens(warm=warm)} warm={warm}"
                f" decision={'forced' if aged else 'fold' if pays else 'skip'}"
            )
            if not aged and not pays:
                # Folding would cost more than keeping: the history stays
                # verbatim and the idle clock stops until the next write. The
                # age bound is untouched; it folds this history in the end.
                await self._repository.forget_idle(guild_id)
                self._detail[guild_id] = gate
                return "fold skipped: costs more than it saves"
            compacted, usage = await self._fold(guild_id, history, warm=warm)
            outcome = "folded (aged)" if aged else "folded"
            self._detail[guild_id] = (
                f"{gate} input={usage['input_tokens']} output={usage['output_tokens']}"
                f" cache_read={usage['cache_read_tokens']}"
                f" cache_write={usage['cache_write_tokens']}"
            )
            await self._record_usage(guild_id, usage)
        await self._writer.save(
            guild_id=guild_id,
            history=json.loads(ModelMessagesTypeAdapter.dump_json(compacted)),
            previous_revision=snapshot.revision,
        )
        # Summary only: nothing for the sweep until the next real write (the
        # save has already dropped the age entry: nothing verbatim is left).
        await self._repository.forget_idle(guild_id)
        return outcome

    async def _replace_unreadable(self, guild_id: str) -> str:
        """Verbatim bytes nobody can use, and no purge can rewrite what it
        cannot parse. The worker cannot delete its Postgres row, so both
        copies become a note that the history was dropped."""
        revision = await self._repository.stored_revision(guild_id)
        await self._writer.save(
            guild_id=guild_id,
            history=json.loads(
                ModelMessagesTypeAdapter.dump_json(memory_note_pair(UNREADABLE_NOTE))
            ),
            previous_revision=revision,
        )
        await self._repository.forget_idle(guild_id)
        return "unreadable replaced"

    async def _fold(
        self, guild_id: str, history: list[ModelMessage], *, warm: bool
    ) -> tuple[list[ModelMessage], dict[str, int]]:
        usage = dict(ZERO_USAGE)

        async def summarize(messages: list[ModelMessage]) -> str:
            summary, spent = await self._summarize(guild_id, messages, warm)
            add_usage(usage, spent)
            return summary

        try:
            # A summary that fails leaves what it was billed in the meter.
            async with wake_meter() as meter:
                try:
                    folded = await asyncio.wait_for(
                        purge_agent_history(history, summarize=summarize),
                        timeout=SUMMARY_TIMEOUT_SECONDS,
                    )
                finally:
                    for spent in meter.usage_by_model().values():
                        add_usage(usage, spent)
        except Exception as error:
            # The bound holds even when the model does not answer: keep the
            # note the history already had, or say the rest was dropped.
            logger.error(
                "proactive idle summary failed, dropping verbatim history\n%s",
                exception_trace(error),
            )
            folded = leading_note_pair(history) or memory_note_pair(UNSUMMARIZED_NOTE)
        return folded, usage

    async def _record_usage(self, guild_id: str, usage: dict[str, int]) -> None:
        if not any(usage.values()):
            return
        try:
            await self._api.record_usage(
                guild_id=guild_id,
                wake_id=f"idle-{uuid4().hex}",
                metered_at=datetime.now(UTC),
                passive=True,
                responses=0,
                entries=[{"model_id": self._model_id, "operation": "agent", **usage}],
            )
        except Exception as error:
            # The fold is still written: losing a usage row beats keeping
            # verbatim history past the idle window.
            logger.error(
                "proactive idle usage report failed guild=%s\n%s",
                guild_id,
                exception_trace(error),
            )
