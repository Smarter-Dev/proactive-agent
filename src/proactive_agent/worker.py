"""Shared worker scheduler; concurrency across guilds, serialization within."""

from __future__ import annotations

import asyncio
import logging
import time

from pydantic_ai.exceptions import ModelHTTPError

from proactive_agent.contracts import DueWake
from proactive_agent.errors import exception_trace, exception_type_name
from proactive_agent.history import HistoryUnavailableError
from proactive_agent.queue import LANES, ReadyRecord, WakeBatch

logger = logging.getLogger(__name__)
UNAVAILABLE_RETRY_DELAYS = (30, 60, 120)
# How often the dead-letter stream is trimmed to the retention window when no
# new dead letter trims it.
DEAD_LETTER_TRIM_SECONDS = 15 * 60


class GuildLeaseLostError(RuntimeError):
    pass


class UnavailableRetriesExhausted(RuntimeError):
    def __init__(self, retries: int):
        self.retries = retries
        super().__init__(f"model returned HTTP 503 after {retries} retries")


class ProactiveWorker:
    def __init__(
        self,
        queue,
        runtimes,
        *,
        concurrency: int = 8,
        max_attempts: int = 5,
        services: tuple = (),
        blocked_users=None,
        scheduled_api=None,
    ):
        self._queue = queue
        self._scheduled_api = scheduled_api
        self._scheduled_guilds: set[str] = set()
        # Long-running side loops (privacy purges, ...) with run(stop).
        self._services = tuple(services)
        # No wake runs until this process has loaded the blocked-users list
        # once; after that it keeps going on the last list it loaded.
        self._blocked_users = blocked_users
        self._enforcing_poll_seconds = 1.0
        self._service_restart_seconds = 1.0
        self._runtimes = runtimes
        self._semaphore = asyncio.Semaphore(concurrency)
        self._max_attempts = max_attempts
        self._tasks: set[asyncio.Task] = set()
        self._sleep_retry = asyncio.sleep

    async def run(self, stop: asyncio.Event) -> None:
        services = [
            asyncio.create_task(self._supervise(service, stop))
            for service in self._services
        ]
        if self._scheduled_api is not None:
            services.append(asyncio.create_task(self._scheduled_loop(stop)))
        try:
            await self._run_wakes(stop)
        finally:
            stop.set()
            await asyncio.gather(*services, return_exceptions=True)

    async def _supervise(self, service, stop: asyncio.Event) -> None:
        """Run a side service until stop, restarting it whenever it dies."""
        restarts = 0
        while not stop.is_set():
            try:
                await service.run(stop)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                restarts += 1
                logger.error(
                    "proactive service died, restarting service=%s type=%s restarts=%d",
                    type(service).__name__,
                    type(error).__name__,
                    restarts,
                )
                try:
                    await asyncio.wait_for(
                        stop.wait(),
                        timeout=min(30, self._service_restart_seconds * restarts),
                    )
                except TimeoutError:
                    pass
            else:
                if not stop.is_set():
                    logger.error(
                        "proactive service returned early, restarting service=%s",
                        type(service).__name__,
                    )
                    await asyncio.sleep(self._service_restart_seconds)

    async def _wait_enforcing(self, stop: asyncio.Event) -> bool:
        if self._blocked_users is None or self._blocked_users.enforcing:
            return True
        logger.warning("proactive worker waiting for the first blocked users list")
        return await self._blocked_users.wait_enforcing(
            stop, poll_seconds=self._enforcing_poll_seconds
        )

    async def _run_wakes(self, stop: asyncio.Event) -> None:
        if not await self._wait_enforcing(stop):
            return
        await self._queue.initialize()
        next_dead_letter_trim = time.monotonic()
        while not stop.is_set():
            if not await self._wait_enforcing(stop):
                return
            if time.monotonic() >= next_dead_letter_trim:
                await self._trim_dead_letters()
                next_dead_letter_trim = time.monotonic() + DEAD_LETTER_TRIM_SECONDS
            reclaimed = await self._queue.reclaim_ready()
            ready = reclaimed or await self._queue.read_ready(block_ms=5_000)
            by_guild: dict[str, list[ReadyRecord]] = {}
            for record in ready:
                by_guild.setdefault(record.guild_id, []).append(record)
            for guild_id, records in by_guild.items():
                task = asyncio.create_task(self._run_guild(guild_id, tuple(records)))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _scheduled_loop(self, stop: asyncio.Event) -> None:
        # Independent of a blocking stream read or a continuous message backlog.
        while not stop.is_set():
            try:
                if not await self._wait_enforcing(stop):
                    return
                after = ""
                while not stop.is_set():
                    due = await self._scheduled_api.due_wakes(after)
                    if not due or due[-1].guild_id <= after or stop.is_set():
                        break
                    after = due[-1].guild_id
                    by_guild: dict[str, list[DueWake]] = {}
                    for row in due:
                        by_guild.setdefault(row.guild_id, []).append(row)
                    for guild_id, rows in by_guild.items():
                        if guild_id in self._scheduled_guilds:
                            continue
                        self._scheduled_guilds.add(guild_id)
                        task = asyncio.create_task(
                            self._run_scheduled(guild_id, rows, stop)
                        )
                        self._tasks.add(task)
                        task.add_done_callback(self._tasks.discard)
            except Exception as error:
                logger.warning(
                    "scheduled wake poll failed type=%s", exception_type_name(error)
                )
            try:
                await asyncio.wait_for(stop.wait(), timeout=15)
            except TimeoutError:
                pass

    async def _run_scheduled(
        self, guild_id: str, rows: list[DueWake], stop: asyncio.Event
    ) -> None:
        try:
            for due in rows:
                async with self._semaphore:
                    if stop.is_set() or (
                        self._blocked_users is not None
                        and not self._blocked_users.enforcing
                    ):
                        return
                    # The same atomic ownership and purge fences as message
                    # wakes. A busy guild stays due for the next poll.
                    lease = await self._queue.acquire_lease(guild_id)
                    if lease is None:
                        return
                    async with lease:
                        wake = await self._scheduled_api.claim_wake(due)
                        if wake is None:
                            continue
                        if not await lease.renew():
                            return
                        batch = WakeBatch(
                            guild_id=guild_id,
                            # A retry shares Discord checkpoints only with its own run.
                            wake_id=str(wake.run_id or wake.id),
                            ready_ids=[],
                            waking=[],
                            pending=[],
                            dropped=0,
                            scheduled=wake,
                        )
                        await self._run_batch(guild_id, batch, lease)
        except Exception as error:
            logger.error(
                "scheduled wake failed guild=%s type=%s",
                guild_id,
                exception_type_name(error),
            )
        finally:
            self._scheduled_guilds.discard(guild_id)

    async def _trim_dead_letters(self) -> None:
        try:
            dropped = await self._queue.trim_dead_letters()
        except Exception as error:  # noqa: BLE001 — retried on the next timer
            logger.error(
                "proactive dead-letter trim failed\n%s", exception_trace(error)
            )
            return
        if dropped:
            logger.info("proactive dead-letter trim dropped=%d", dropped)

    async def _run_guild(self, guild_id: str, ready: tuple[ReadyRecord, ...]) -> None:
        while True:
            if not await self._queue.externally_owned(guild_id):
                await self._queue.discard_embedded_ready(guild_id, ready)
                return
            if self._blocked_users is not None and not self._blocked_users.enforcing:
                # No blocked-users list loaded yet: take no wake lease.
                await asyncio.sleep(self._enforcing_poll_seconds)
                continue
            async with self._semaphore:
                # Checked again after the semaphore wait, right before the
                # lease: the list must have been loaded once.
                if (
                    self._blocked_users is not None
                    and not self._blocked_users.enforcing
                ):
                    lease = None
                else:
                    lease = await self._queue.acquire_lease(guild_id)
                if lease is not None:
                    await self._run_guild_with_lease(guild_id, ready, lease)
                    return
            # This worker already owns the ready records. Keep them hot while
            # another wake for the guild finishes instead of abandoning them
            # until the stream's multi-minute reclaim timeout.
            await asyncio.sleep(0.25)

    async def _run_guild_with_lease(
        self, guild_id: str, ready: tuple[ReadyRecord, ...], lease
    ) -> None:
        async with lease:
            # The shared lane's wake, then the forum-post lane's (#248): two
            # wakes with identities of their own, never one spanning both.
            for forum in LANES:
                if forum and not await lease.renew():
                    # Lost while the first wake ran: the next owner runs it.
                    return
                lane_ready = tuple(
                    record
                    for record in ready
                    if getattr(record, "forum", False) == forum
                )
                batch = await self._queue.build_batch(guild_id, ready, forum=forum)
                if batch is None:
                    await self._queue.acknowledge_ready(lane_ready)
                    continue
                await self._run_batch(guild_id, batch, lease)

    async def _run_batch(self, guild_id: str, batch, lease) -> None:
        """Run one wake under the guild lease, acknowledging it when done."""
        renew_task = asyncio.create_task(self._renew_lease(lease))
        process_task = None
        runtime = None
        scheduled = batch.scheduled if isinstance(batch, WakeBatch) else None
        processed = False
        started = time.monotonic()
        try:
            runtime = await self._runtimes.get(guild_id)
            process_task = asyncio.create_task(
                self._process_with_unavailable_retries(runtime, batch)
            )
            done, _pending = await asyncio.wait(
                {process_task, renew_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if renew_task in done:
                # Propagates GuildLeaseLostError and cancels in-flight
                # Discord/API work before another replica takes over.
                await renew_task
            await process_task
            processed = True
            if scheduled:
                try:
                    await self._scheduled_api.finish_wake(scheduled, success=True)
                except Exception:
                    # A lost reply can mean the next run already exists.
                    # Retry the same fenced finish, never report a failed run.
                    await self._scheduled_api.finish_wake(scheduled, success=True)
            else:
                await self._queue.acknowledge(batch)
            # The only line a healthy wake writes. Without it an idle
            # agent and a dead one leave identical logs.
            logger.info(
                "proactive guild wake completed guild=%s wake=%s notifications=%d dropped=%d duration=%.2fs",
                guild_id,
                batch.wake_id,
                len(batch.notifications),
                batch.dropped,
                time.monotonic() - started,
            )
        except HistoryUnavailableError:
            # A purge left the guild's v1 history tombstoned and will be
            # retried. Leave Redis records pending. A scheduled claim
            # becomes eligible again after its database lease expires.
            logger.warning(
                "proactive guild wake deferred, history unavailable guild=%s wake=%s",
                guild_id,
                batch.wake_id,
            )
        except Exception as error:
            # Types and frames only: a provider error can quote the
            # prompt, and so members' messages from other channels.
            logger.error(
                "proactive guild wake failed guild=%s wake=%s\n%s",
                guild_id,
                batch.wake_id,
                exception_trace(error),
            )
            if scheduled:
                if not processed:
                    await self._scheduled_api.finish_wake(scheduled, success=False)
                return
            detail = exception_type_name(error)
            unavailable = isinstance(error, UnavailableRetriesExhausted)
            dead_lettered = await self._queue.record_failure(
                batch,
                error=detail,
                max_attempts=1 if unavailable else self._max_attempts,
            )
            if dead_lettered:
                if unavailable and runtime is not None:
                    await self._record_unavailable_note(
                        runtime, batch, retries=error.retries, recovered=False
                    )
                logger.error(
                    "proactive guild wake dead-lettered guild=%s wake=%s",
                    guild_id,
                    batch.wake_id,
                )
                await self._announce_failure(runtime, batch, detail)
            # Below the ceiling records remain pending for reclaim.
        finally:
            renew_task.cancel()
            cleanup_tasks = [renew_task]
            if process_task is not None:
                process_task.cancel()
                cleanup_tasks.append(process_task)
            await asyncio.gather(*cleanup_tasks, return_exceptions=True)

    async def _process_with_unavailable_retries(self, runtime, batch) -> None:
        for retries in range(len(UNAVAILABLE_RETRY_DELAYS) + 1):
            try:
                await runtime.process(batch)
            except ModelHTTPError as error:
                if error.status_code != 503:
                    raise
                if retries == len(UNAVAILABLE_RETRY_DELAYS):
                    raise UnavailableRetriesExhausted(retries) from error
                delay = UNAVAILABLE_RETRY_DELAYS[retries]
                logger.warning(
                    "proactive model unavailable guild=%s wake=%s retry=%d delay=%ds",
                    batch.guild_id,
                    batch.wake_id,
                    retries + 1,
                    delay,
                )
                await self._sleep_retry(delay)
            else:
                if retries:
                    await self._record_unavailable_note(
                        runtime, batch, retries=retries, recovered=True
                    )
                return

    async def _record_unavailable_note(
        self, runtime, batch, *, retries: int, recovered: bool
    ) -> None:
        try:
            await runtime.record_unavailable_retries(
                batch, retries=retries, recovered=recovered
            )
        except Exception as error:
            logger.error(
                "proactive unavailable history note failed guild=%s wake=%s\n%s",
                batch.guild_id,
                batch.wake_id,
                exception_trace(error),
            )

    async def _announce_failure(self, runtime, batch, detail: str) -> None:
        """Tell the guild a wake was dropped, without ever raising.

        A dead-lettered wake is already the bad path; a failure to announce
        it must not replace the logged cause with its own traceback.
        """
        if runtime is None:
            return
        try:
            channel_id = await runtime.report_failure(batch, detail)
        except Exception as error:
            logger.error(
                "proactive failure notice failed guild=%s wake=%s\n%s",
                batch.guild_id,
                batch.wake_id,
                exception_trace(error),
            )
            return
        if channel_id is not None:
            logger.info(
                "proactive failure notice sent guild=%s wake=%s channel=%s",
                batch.guild_id,
                batch.wake_id,
                channel_id,
            )

    async def _renew_lease(self, lease) -> None:
        while True:
            await asyncio.sleep(min(5, max(1, lease.ttl_seconds / 3)))
            if not await lease.renew():
                raise GuildLeaseLostError(
                    f"lost proactive guild lease guild={lease.guild_id}"
                )
