"""The idle fold's timing and cost, and the 24-hour cap (#532)."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import fakeredis.aioredis
import pytest
from purge_fakes import GUILD, FakeAPI, dump
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimitExceeded

import proactive_agent.fold_cost as fold_cost
from proactive_agent.agent import (
    COMPACTION_PROMPT,
    build_kimi_agent,
    is_summary_only,
    memory_note_pair,
    wake_shaped_summary,
)
from proactive_agent.history import (
    DebouncedHistoryWriter,
    GuildHistoryRepository,
    build_snapshot,
    history_checksum,
    oldest_verbatim_at,
)
from proactive_agent.idle import (
    AGE_FOLD_AT,
    FENCE_SECONDS,
    IDLE_WINDOW,
    MAX_VERBATIM_AGE,
    POSTGRES_SCRUB_AT,
    SUMMARY_TIMEOUT_SECONDS,
    SWEEP_TICK,
    WARM_FOR,
    IdleHistoryCompactor,
)
from proactive_agent.keys import (
    HISTORY_AGE_INDEX_KEY,
    HISTORY_IDLE_INDEX_KEY,
    history_key,
    history_meta_key,
    ownership_key,
)
from proactive_agent.models import ANTHROPIC_CACHE_TTL_SECONDS
from proactive_agent.queue import RedisWakeQueue

IDLE = IDLE_WINDOW.total_seconds()
VERBATIM = "my cat Miso is sick"
HOUR = 3600.0


@pytest.fixture
def real_gate(monkeypatch):
    """The conftest forces the cost gate open; these tests want the real one."""
    monkeypatch.setattr(
        "proactive_agent.idle.fold_pays_estimated", fold_cost.fold_pays_estimated
    )


def turn(at: datetime, text: str = VERBATIM) -> list:
    """One wake: the brief at ``at``, the agent's answer a second later."""
    return [
        ModelRequest(parts=[UserPromptPart(text, timestamp=at)]),
        ModelResponse(parts=[TextPart("noted")], timestamp=at + timedelta(seconds=1)),
    ]


def ago(seconds: float) -> datetime:
    return datetime.now(UTC) - timedelta(seconds=seconds)


class Clock:
    def __init__(self):
        self.offset = 0.0

    def __call__(self) -> float:
        return time.time() + self.offset


class World:
    def __init__(self, redis_client):
        self.redis = redis_client
        self.api = FakeAPI()
        self.repository = GuildHistoryRepository(redis_client, self.api)
        self.writer = DebouncedHistoryWriter(
            self.repository, self.api, debounce_seconds=0
        )
        self.queue = RedisWakeQueue(redis_client, consumer_name="test")
        self.clock = Clock()
        self.asked: list[tuple[str, bool]] = []
        self.fail = False

    async def summarize(self, guild_id, messages, warm):
        self.asked.append((guild_id, warm))
        if self.fail:
            raise RuntimeError("provider down")
        return "kai and nia talked about pets", {"input_tokens": 5, "output_tokens": 1}

    def compactor(self) -> IdleHistoryCompactor:
        return IdleHistoryCompactor(
            self.redis,
            self.queue,
            self.repository,
            self.writer,
            summarize=self.summarize,
            api=self.api,
            model_id="agent-model",
            discord=None,
            clock=self.clock,
        )

    async def save(self, history, *, revision=0, fresh=False, wake=True):
        """A wake's own save, unless ``wake=False`` (the dream's)."""
        return await self.writer.save(
            guild_id=GUILD,
            history=dump(history),
            previous_revision=revision,
            freshly_compacted=fresh,
            wake_shaped=wake,
        )

    async def stored(self) -> list[dict]:
        await self.writer.flush(GUILD)
        return json.loads(await self.redis.get(history_key(GUILD)))["history"]


@pytest.fixture
def redis_client():
    return fakeredis.aioredis.FakeRedis(decode_responses=False)


@pytest.fixture
async def world(redis_client):
    value = World(redis_client)
    await redis_client.set(ownership_key(GUILD), "external")
    yield value
    await value.writer.close(timeout=1)


def big_history(tokens: int, *, since: datetime | None = None) -> list:
    """About ``tokens`` of verbatim history (the sweep counts four characters
    to a token), the first message at ``since``."""
    return turn(since or ago(60), VERBATIM + " " + "x" * (tokens * 4))


# -- the window ------------------------------------------------------------------


def test_the_idle_window_is_the_cache_ttl_less_a_margin():
    assert ANTHROPIC_CACHE_TTL_SECONDS == 3600
    assert IDLE_WINDOW == timedelta(minutes=55)
    assert IDLE_WINDOW < WARM_FOR < timedelta(seconds=ANTHROPIC_CACHE_TTL_SECONDS)


def test_the_age_bound_folds_before_twenty_four_hours():
    assert MAX_VERBATIM_AGE == timedelta(hours=24)
    assert AGE_FOLD_AT < MAX_VERBATIM_AGE
    assert AGE_FOLD_AT == timedelta(hours=21)


def test_the_worst_case_age_of_a_verbatim_message_is_under_24_hours():
    """The arithmetic behind "at most 24 hours" (smarter-dev pins the same).

    1. The worker folds at ``AGE_FOLD_AT``. The fold is done, and its
       history flushed to Postgres, within a tick, the summary's bound, a
       fence that holds the sweep for a few ticks and the 5 s debounce.
    2. smarter-dev's hourly retention sweep scrubs a Postgres row whose oldest
       verbatim message is ``POSTGRES_SCRUB_AT`` old. That has to be later
       than (1), or the scrub races a fold in progress.
    3. The scrub lands at most one cron period after the row crosses that age,
       plus the Job's whole life (the CronJob's ``activeDeadlineSeconds`` is
       600, 10 minutes). One skipped run adds another period and is budgeted.
    """
    debounce = timedelta(seconds=5)
    fold_done = (
        AGE_FOLD_AT
        + SWEEP_TICK
        + timedelta(seconds=SUMMARY_TIMEOUT_SECONDS)
        + timedelta(seconds=FENCE_SECONDS)
        + debounce
    )
    assert fold_done < POSTGRES_SCRUB_AT
    cron_period = timedelta(hours=1)
    job_deadline = timedelta(minutes=10)  # activeDeadlineSeconds: 600
    skipped_runs = 1
    scrub_lands = POSTGRES_SCRUB_AT + (1 + skipped_runs) * cron_period + job_deadline
    assert scrub_lands == timedelta(hours=23, minutes=55)
    assert scrub_lands < MAX_VERBATIM_AGE
    assert MAX_VERBATIM_AGE - scrub_lands >= timedelta(minutes=5)
    # The literal smarter-dev's retention_policy.py repeats.
    assert POSTGRES_SCRUB_AT == timedelta(hours=21, minutes=45)


# -- the age clock ---------------------------------------------------------------


def test_the_age_is_the_oldest_verbatim_message_and_ignores_the_note():
    long_ago = ago(20 * HOUR)
    history = [*memory_note_pair("note"), *turn(long_ago), *turn(ago(60))]
    assert oldest_verbatim_at(dump(history)) == pytest.approx(
        long_ago.timestamp(), abs=1
    )
    # Nothing verbatim: the note alone has no age.
    assert oldest_verbatim_at(dump(memory_note_pair("note"))) is None
    assert oldest_verbatim_at([]) is None


async def test_a_busy_guild_is_folded_at_the_age_bound(world):
    # Written a minute ago (not idle), but its oldest message is old enough.
    await world.save([*turn(ago(AGE_FOLD_AT.total_seconds() + 60)), *turn(ago(60))])

    assert await world.compactor().sweep_once() == {GUILD: "folded (aged)"}

    assert is_summary_only(
        ModelMessagesTypeAdapter.validate_json(json.dumps(await world.stored()))
    )
    assert VERBATIM not in json.dumps(await world.stored())
    # The fold ran warm: the last write was a minute ago.
    assert world.asked == [(GUILD, True)]
    assert await world.redis.zscore(HISTORY_AGE_INDEX_KEY, GUILD) is None


async def test_a_busy_guild_younger_than_the_bound_is_left_alone(world):
    # Negative control: a minute short of the fold point.
    await world.save([*turn(ago(AGE_FOLD_AT.total_seconds() - 60)), *turn(ago(60))])
    before = await world.redis.get(history_key(GUILD))

    assert await world.compactor().sweep_once() == {}
    assert world.asked == []
    assert await world.redis.get(history_key(GUILD)) == before


async def test_the_kept_tail_of_a_size_compaction_keeps_its_age(world):
    # A wake's compaction stored note + the 8 kept messages, whose times are
    # theirs; the clock does not restart at the compaction.
    old = ago(AGE_FOLD_AT.total_seconds() + 60)
    await world.save([*memory_note_pair("earlier"), *turn(old), *turn(ago(60))])
    assert await world.redis.zscore(HISTORY_AGE_INDEX_KEY, GUILD) == pytest.approx(
        old.timestamp(), abs=1
    )

    assert await world.compactor().sweep_once() == {GUILD: "folded (aged)"}
    assert VERBATIM not in json.dumps(await world.stored())


async def test_a_failed_summary_still_drops_the_verbatim_text_at_the_bound(world):
    world.fail = True
    await world.save([*turn(ago(AGE_FOLD_AT.total_seconds() + 60)), *turn(ago(60))])

    assert await world.compactor().sweep_once() == {GUILD: "folded (aged)"}

    stored = await world.stored()
    assert is_summary_only(ModelMessagesTypeAdapter.validate_json(json.dumps(stored)))
    assert VERBATIM not in json.dumps(stored)


async def test_the_age_survives_a_restart(world):
    old = ago(AGE_FOLD_AT.total_seconds() + 60)
    await world.save([*turn(old), *turn(ago(60))])
    # A history from before the index existed, or a Redis that lost it.
    await world.redis.delete(HISTORY_AGE_INDEX_KEY)

    assert await world.repository.index_ages() == 1

    assert await world.redis.zscore(HISTORY_AGE_INDEX_KEY, GUILD) == pytest.approx(
        old.timestamp(), abs=1
    )
    # A new process, nothing in RAM.
    assert await world.compactor().sweep_once() == {GUILD: "folded (aged)"}


async def test_a_worker_that_was_down_folds_an_aged_history_on_startup(world):
    """Its first sweep runs at once: no wake has to come, and the age index
    is rebuilt from the stored history if Redis lost it."""
    await world.save([*turn(ago(AGE_FOLD_AT.total_seconds() + 3600)), *turn(ago(60))])
    await world.redis.delete(HISTORY_AGE_INDEX_KEY)
    stop = asyncio.Event()
    compactor = world.compactor()
    run = asyncio.create_task(compactor.run(stop))
    for _ in range(100):
        if world.asked:
            break
        await asyncio.sleep(0.01)
    stop.set()
    await asyncio.wait_for(run, 5)

    assert world.asked
    assert VERBATIM not in json.dumps(await world.stored())


async def test_a_purge_rewrite_does_not_reset_the_age(world):
    old = ago(AGE_FOLD_AT.total_seconds() + 60)
    snapshot = await world.save([*turn(old), *turn(ago(60))])
    # The purge rewrote the history and kept the messages that were not the
    # purged member's, with the times they had.
    kept = build_snapshot(
        GUILD,
        dump([*turn(old, "nia asked about Rust"), *turn(ago(30))]),
        revision=snapshot.revision + 1000,
    )
    await world.repository.write_purged(kept)
    assert await world.redis.zscore(HISTORY_AGE_INDEX_KEY, GUILD) == pytest.approx(
        old.timestamp(), abs=1
    )
    assert await world.compactor().sweep_once() == {GUILD: "folded (aged)"}


async def test_a_purge_that_leaves_only_the_note_clears_the_age(world):
    snapshot = await world.save([*turn(ago(AGE_FOLD_AT.total_seconds() + 60))])
    await world.repository.write_purged(
        build_snapshot(
            GUILD, dump(memory_note_pair("note")), revision=snapshot.revision + 1000
        )
    )
    assert await world.redis.zscore(HISTORY_AGE_INDEX_KEY, GUILD) is None


async def test_a_stale_age_entry_is_corrected_from_the_stored_history(world):
    await world.save(turn(ago(60)))
    await world.redis.zadd(HISTORY_AGE_INDEX_KEY, {GUILD: time.time() - 2 * 86400})

    assert await world.compactor().sweep_once() == {GUILD: "written since"}
    assert await world.redis.zscore(HISTORY_AGE_INDEX_KEY, GUILD) == pytest.approx(
        time.time() - 60, abs=5
    )


async def test_a_fresh_tail_past_the_bound_is_dropped_without_a_model_call(world):
    await world.save(
        [*memory_note_pair("earlier"), *turn(ago(AGE_FOLD_AT.total_seconds() + 60))],
        fresh=True,
    )

    assert await world.compactor().sweep_once() == {GUILD: "tail dropped"}
    assert world.asked == []


# -- the cost gate ----------------------------------------------------------------


async def test_a_small_history_is_not_folded_at_the_idle_window(world, real_gate):
    await world.save(turn(ago(60)))
    before = await world.redis.get(history_key(GUILD))
    world.clock.offset = IDLE + 1

    outcomes = await world.compactor().sweep_once()

    assert outcomes == {GUILD: "fold skipped: costs more than it saves"}
    assert world.asked == []
    assert await world.redis.get(history_key(GUILD)) == before
    # Out of the idle sweep until the next write, still on the age clock.
    assert await world.redis.zscore(HISTORY_IDLE_INDEX_KEY, GUILD) is None
    assert await world.redis.zscore(HISTORY_AGE_INDEX_KEY, GUILD) is not None


async def test_a_skipped_history_is_still_folded_at_the_age_bound(world, real_gate):
    await world.save(turn(ago(60)))
    world.clock.offset = IDLE + 1
    assert (await world.compactor().sweep_once())[GUILD].startswith("fold skipped")

    world.clock.offset = AGE_FOLD_AT.total_seconds() + 120

    assert await world.compactor().sweep_once() == {GUILD: "folded (aged)"}
    assert VERBATIM not in json.dumps(await world.stored())


async def test_a_large_history_is_folded_at_the_idle_window(world, real_gate):
    size = fold_cost.break_even_tokens(warm=True)
    await world.save(big_history(size * 2))
    world.clock.offset = IDLE + 1

    assert await world.compactor().sweep_once() == {GUILD: "folded"}
    assert world.asked == [(GUILD, True)]


async def test_the_gate_decides_on_the_size_just_either_side_of_break_even(
    world, real_gate
):
    size = fold_cost.break_even_estimated_tokens(warm=True)
    # JSON overhead makes the sweep's count a little over the text's.
    await world.save(big_history(size - 500))
    world.clock.offset = IDLE + 1
    assert (await world.compactor().sweep_once())[GUILD].startswith("fold skipped")


async def test_a_cold_cache_is_folded_without_the_message_breakpoint(world, real_gate):
    await world.save(big_history(fold_cost.break_even_estimated_tokens(warm=False) * 2))
    world.clock.offset = WARM_FOR.total_seconds() + 30

    assert await world.compactor().sweep_once() == {GUILD: "folded"}
    assert world.asked == [(GUILD, False)]


async def test_a_cold_fold_just_under_the_cold_break_even_is_skipped(world, real_gate):
    size = fold_cost.break_even_estimated_tokens(warm=False)
    assert size == 44_768
    await world.save(big_history(size - 600))
    world.clock.offset = WARM_FOR.total_seconds() + 30

    outcomes = await world.compactor().sweep_once()

    assert outcomes[GUILD].startswith("fold skipped")
    assert world.asked == []


async def test_a_cold_fold_the_estimate_overstates_is_skipped(world, real_gate):
    # An estimate above the true cold break-even (34,919) but under the
    # break-even for an estimate (44,768): at the worst measured bias (real is
    # 0.78 of the estimate) the real history is below break-even, and folding
    # it would cost more than the cache miss it avoids.
    true_break_even = fold_cost.break_even_tokens(warm=False)
    size = true_break_even + 600
    assert size < fold_cost.break_even_estimated_tokens(warm=False)
    await world.save(big_history(size))
    world.clock.offset = WARM_FOR.total_seconds() + 30

    outcomes = await world.compactor().sweep_once()

    assert outcomes[GUILD].startswith("fold skipped")
    assert world.asked == []


async def test_a_cold_fold_just_over_the_cold_break_even_runs(world, real_gate):
    size = fold_cost.break_even_estimated_tokens(warm=False)
    await world.save(big_history(size + 600))
    world.clock.offset = WARM_FOR.total_seconds() + 30

    assert await world.compactor().sweep_once() == {GUILD: "folded"}
    assert world.asked == [(GUILD, False)]


async def test_the_aged_fold_runs_whatever_the_cold_price(world, real_gate):
    # One message: far under both break-evens, and the cache is long gone.
    await world.save(turn(ago(60)))
    world.clock.offset = AGE_FOLD_AT.total_seconds() + 120

    assert await world.compactor().sweep_once() == {GUILD: "folded (aged)"}
    assert world.asked == [(GUILD, False)]
    assert VERBATIM not in json.dumps(await world.stored())


# -- priced warm only from a wake's own save (#532) -------------------------------


async def wake_then_dream(world, monkeypatch, tokens: int, *, wake_hours_ago=2.0):
    """A wake's save ``wake_hours_ago`` back, then the dream's save now."""
    real = time.time()
    with monkeypatch.context() as patched:
        patched.setattr(time, "time", lambda: real - wake_hours_ago * HOUR)
        first = await world.save(big_history(tokens))
    await world.save(big_history(tokens), revision=first.revision, wake=False)


async def test_a_fold_after_a_dream_save_is_priced_cold(world, real_gate, monkeypatch):
    """Both production misses were folds 56 minutes after the dream: its save
    restarted the idle clock, the fold was priced warm, and the cache the wake
    wrote was long gone. The size sits between the warm and the cold
    break-even, so a warm price folds it (and loses) and a cold price skips."""
    size = fold_cost.break_even_estimated_tokens(warm=True) * 2
    assert size < fold_cost.break_even_estimated_tokens(warm=False)
    await wake_then_dream(world, monkeypatch, size)
    world.clock.offset = IDLE + 1

    outcomes = await world.compactor().sweep_once()

    assert outcomes[GUILD].startswith("fold skipped")
    assert world.asked == []


async def test_a_fold_after_a_dream_is_priced_cold_even_inside_the_warm_window(
    world, real_gate, monkeypatch
):
    """The wake wrote the cache 10 minutes before the dream: still not warm
    at the fold, 55 minutes after the dream, which is past the cache's TTL."""
    size = fold_cost.break_even_estimated_tokens(warm=True) * 2
    await wake_then_dream(world, monkeypatch, size, wake_hours_ago=10 / 60)
    world.clock.offset = IDLE + 1

    assert (await world.compactor().sweep_once())[GUILD].startswith("fold skipped")


async def test_a_dream_save_does_not_move_the_warm_stamp_but_a_wake_does(world):
    assert await world.repository.warm_state(GUILD) is None
    first = await world.save(turn(ago(60)))
    stamp = await world.repository.warm_state(GUILD)
    assert stamp is not None

    await asyncio.sleep(0.01)
    second = await world.save(turn(ago(60)), revision=first.revision, wake=False)
    assert await world.repository.warm_state(GUILD) == stamp
    # The idle clock is the dream's save: the stamps are not the same thing.
    written_at, _fresh = await world.repository.idle_state(GUILD)
    assert written_at > stamp

    await world.save(turn(ago(60)), revision=second.revision)
    assert await world.repository.warm_state(GUILD) > stamp


async def test_a_history_with_no_wake_stamp_is_priced_cold(world, real_gate):
    """A guild whose meta hash predates the field: cold, the safe side."""
    size = fold_cost.break_even_estimated_tokens(warm=True) * 2
    await world.save(big_history(size))
    await world.redis.hdel(history_meta_key(GUILD), "warm_at")
    world.clock.offset = IDLE + 1

    assert (await world.compactor().sweep_once())[GUILD].startswith("fold skipped")


def test_the_dream_saves_without_the_wake_stamp():
    """The dream's own call into the writer leaves ``wake_shaped`` off."""
    import inspect

    from proactive_agent import dream

    assert "wake_shaped" not in inspect.getsource(dream.DreamService._keep_exchange)
    default = inspect.signature(DebouncedHistoryWriter.save).parameters["wake_shaped"]
    assert default.default is False


async def test_a_wakes_own_save_is_the_wake_shaped_one():
    """The runtime's end-of-wake and compaction saves are what price a fold
    warm; the dream's and the idle fold's saves are not."""
    from types import SimpleNamespace

    from proactive_agent.runtime import GuildRuntime

    seen: dict = {}

    class Writer:
        async def save(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(revision=1)

    runtime = SimpleNamespace(
        history_writer=Writer(), guild_id=GUILD, history_revision=0
    )
    await GuildRuntime._save_history(runtime, [])

    assert seen["wake_shaped"] is True


# -- the outcome line (#532) --------------------------------------------------------


async def test_a_folded_outcome_logs_the_gate_and_what_the_fold_used(
    world, real_gate, caplog
):
    size = fold_cost.break_even_estimated_tokens(warm=True) * 2
    await world.save(big_history(size))
    world.clock.offset = IDLE + 1

    with caplog.at_level("INFO", logger="proactive_agent.idle"):
        await world.compactor().sweep_once()

    line = next(r.getMessage() for r in caplog.records if "outcome=" in r.getMessage())
    assert "outcome=folded " in line
    assert "warm=True decision=fold" in line
    assert "break_even=18377" in line
    assert "input=5 output=1 cache_read=0 cache_write=0" in line
    estimate = int(line.split("estimate=")[1].split()[0])
    assert f"priced={int(estimate * fold_cost.ESTIMATE_RATIO_FLOOR)}" in line


async def test_a_skipped_outcome_logs_the_gate_and_no_usage(world, real_gate, caplog):
    await world.save(turn(ago(60)))
    world.clock.offset = IDLE + 1

    with caplog.at_level("INFO", logger="proactive_agent.idle"):
        await world.compactor().sweep_once()

    line = next(r.getMessage() for r in caplog.records if "outcome=" in r.getMessage())
    assert "outcome=fold skipped: costs more than it saves estimate=" in line
    assert "warm=True decision=skip" in line
    assert "cache_read" not in line


async def test_a_dream_priced_fold_logs_warm_false(
    world, real_gate, caplog, monkeypatch
):
    size = fold_cost.break_even_estimated_tokens(warm=False) * 2
    await wake_then_dream(world, monkeypatch, size)
    world.clock.offset = IDLE + 1

    with caplog.at_level("INFO", logger="proactive_agent.idle"):
        await world.compactor().sweep_once()

    line = next(r.getMessage() for r in caplog.records if "outcome=" in r.getMessage())
    assert "warm=False decision=fold" in line
    assert "break_even=44768" in line


async def test_the_forced_fold_logs_forced(world, real_gate, caplog):
    await world.save(turn(ago(60)))
    world.clock.offset = AGE_FOLD_AT.total_seconds() + 120

    with caplog.at_level("INFO", logger="proactive_agent.idle"):
        await world.compactor().sweep_once()

    line = next(r.getMessage() for r in caplog.records if "outcome=" in r.getMessage())
    assert "outcome=folded (aged) " in line and "decision=forced" in line


# The 8 folds production ran (Dec 2-3 2026, the live guild): real history size
# H (request input less the 8,198 prefix and 820 prompt), the output tokens, and
# whether the gate priced it warm now that only a wake's own save counts. Rows 1
# and 7 followed the nightly dream's save, so they are cold; the others followed
# a wake. Every one has to be skipped.
PRODUCTION_FOLDS = [
    ("12-02 00:57", 18_644, 4_274, False, 0.3068),
    ("12-02 04:22", 8_865, 4_118, True, 0.0928),
    ("12-02 16:58", 6_971, 3_570, True, 0.0814),
    ("12-02 19:30", 7_480, 3_584, True, 0.0815),
    ("12-02 21:24", 6_387, 3_783, True, 0.0867),
    ("12-02 23:58", 6_078, 3_640, True, 0.0840),
    ("12-03 00:56", 6_157, 3_562, False, 0.1354),
    ("12-03 12:28", 9_841, 3_682, True, 0.0839),
]


@pytest.mark.parametrize("row", PRODUCTION_FOLDS, ids=lambda row: row[0])
def test_every_production_fold_is_skipped_by_the_new_rule(row):
    _when, history, output, warm, spent = row
    assert output <= fold_cost.NOTE_TOKENS + fold_cost.THINKING_TOKENS
    # What the gate sees: the estimate runs up to 1 / 0.78 high.
    worst_estimate = int(history / fold_cost.ESTIMATE_RATIO_FLOOR) + 1
    assert not fold_cost.fold_pays(history, warm=warm)
    assert not fold_cost.fold_pays_estimated(worst_estimate, warm=warm)
    # The rule's own books: the fold cost more than the cache write it saved.
    assert spent > fold_cost.fold_saving(history)
    assert fold_cost.fold_cost(history, warm=warm) > fold_cost.fold_saving(history)


def test_the_break_even_is_the_formula_in_the_module_doc():
    warm = fold_cost.break_even_tokens(warm=True)
    cold = fold_cost.break_even_tokens(warm=False)
    # A cold fold bills the history at the input price, not the read price,
    # so it needs a bigger history to pay.
    assert warm < cold
    assert not fold_cost.fold_pays(warm - 1, warm=True)
    assert fold_cost.fold_pays(warm, warm=True)
    # H > (write + output (N+T)/N) / (write - read) N + (read S + write P) / (write - read)
    n, t = fold_cost.NOTE_TOKENS, fold_cost.THINKING_TOKENS
    read, write, out = (
        fold_cost.CACHE_READ_PRICE,
        fold_cost.CACHE_WRITE_PRICE,
        fold_cost.OUTPUT_PRICE,
    )
    closed = (
        n * write
        + out * (n + t)
        + read * fold_cost.PREFIX_TOKENS
        + write * fold_cost.PROMPT_TOKENS
    ) / (write - read)
    assert warm == pytest.approx(closed, abs=2)


# -- the request ------------------------------------------------------------------


class Wire:
    def __init__(self, *, call_a_tool=False):
        self.infos: list[AgentInfo] = []
        self.sent: list[list] = []
        self.call_a_tool = call_a_tool

    def model(self):
        def respond(messages, info: AgentInfo):
            self.infos.append(info)
            self.sent.append(list(messages))
            if self.call_a_tool:
                return ModelResponse(parts=[ToolCallPart("list_channels", {})])
            return ModelResponse(
                parts=[
                    ThinkingPart("the note", provider_name="anthropic"),
                    TextPart("NOTE"),
                ]
            )

        return FunctionModel(respond, model_name="claude-fold-test")


def _thinking_history():
    return [
        ModelRequest(parts=[UserPromptPart("brief", timestamp=ago(100))]),
        ModelResponse(
            parts=[
                ThinkingPart("signed", signature="sig", provider_name="anthropic"),
                TextPart("answer"),
            ],
            model_name="claude-fold-test",
        ),
    ]


async def test_the_fold_is_the_wakes_own_request_plus_the_compaction_prompt():
    wire = Wire()
    agent = build_kimi_agent(wire.model(), system_prompt="GUILD PROMPT")

    note, _usage = await wake_shaped_summary(agent, _thinking_history(), warm=True)

    assert note == "NOTE"
    [info] = wire.infos
    # The same tools and instructions a wake sends, and the cache setting the
    # model carries untouched.
    assert info.instructions == "GUILD PROMPT"
    assert {tool.name for tool in info.function_tools} == {
        tool.name for tool in agent._function_toolset.tools.values()
    }
    assert info.function_tools
    assert (
        not info.model_settings or "anthropic_cache_messages" not in info.model_settings
    )
    # The history as the wake sent it, thinking kept, then the prompt.
    [sent] = wire.sent
    assert any(
        isinstance(part, ThinkingPart)
        for message in sent
        if isinstance(message, ModelResponse)
        for part in message.parts
    )
    assert sent[-1].parts[-1].content == COMPACTION_PROMPT


async def test_a_cold_fold_sends_no_cache_breakpoints_at_all():
    wire = Wire()
    agent = build_kimi_agent(wire.model(), system_prompt="GUILD PROMPT")

    await wake_shaped_summary(agent, _thinking_history(), warm=False)

    settings = wire.infos[0].model_settings
    # The cold price in fold_cost has no cache write in it: none may be sent.
    assert settings["anthropic_cache_messages"] is False
    assert settings["anthropic_cache_tool_definitions"] is False
    assert settings["anthropic_cache_instructions"] is False


async def test_another_models_thinking_is_dropped_as_in_a_wake():
    wire = Wire()
    agent = build_kimi_agent(wire.model(), system_prompt="GUILD PROMPT")
    history = _thinking_history()
    history[1].model_name = "claude-someone-else"

    await wake_shaped_summary(agent, history, warm=True)

    assert not any(
        isinstance(part, ThinkingPart)
        for message in wire.sent[0]
        if isinstance(message, ModelResponse)
        for part in message.parts
    )


async def test_a_tool_call_in_the_fold_is_refused_before_it_runs():
    wire = Wire(call_a_tool=True)
    agent = build_kimi_agent(wire.model(), system_prompt="GUILD PROMPT")

    with pytest.raises(UsageLimitExceeded):
        await wake_shaped_summary(agent, _thinking_history(), warm=True)

    assert len(wire.infos) == 1


def test_the_worker_and_the_bot_price_a_fold_the_same():
    """smarter-dev's ``bot/proactive/fold_cost.py`` pins this same table."""
    assert fold_cost.break_even_tokens(warm=True) == 14334
    # The bot's own fold sends no tools or instructions, so its cold table
    # is smaller (smarter-dev pins 27541 for it).
    assert fold_cost.break_even_tokens(warm=False) == 34919
    for tokens, warm, expected in (
        (14333, True, False),
        (14334, True, True),
        (34918, False, False),
        (34919, False, True),
        (27541, False, False),
        (3308, True, False),
        (0, True, False),
    ):
        assert fold_cost.fold_pays(tokens, warm=warm) is expected


def test_the_output_term_is_the_highest_production_fold_not_the_mean():
    """The first 8 production folds output 3,562-4,274 tokens and the live
    note is about 2,200; the rule is priced on the expensive fold."""
    assert fold_cost.NOTE_TOKENS == 2_200
    assert fold_cost.NOTE_TOKENS + fold_cost.THINKING_TOKENS == 4_300
    assert fold_cost.NOTE_TOKENS + fold_cost.THINKING_TOKENS >= 4_274


def test_the_gate_prices_an_estimate_at_the_lowest_measured_ratio():
    """The estimate runs high (real / estimate 0.820-0.905 in nine samples, 0.787
    in the worst the reviewer measured); the gate folds only when the real size
    would pay at ``ESTIMATE_RATIO_FLOOR`` of the estimate. smarter-dev pins the
    same table."""
    assert fold_cost.ESTIMATE_RATIO_FLOOR == 0.78
    assert fold_cost.break_even_estimated_tokens(warm=True) == 18377
    assert fold_cost.break_even_estimated_tokens(warm=False) == 44768
    for tokens, warm, expected in (
        (18376, True, False),
        (18377, True, True),
        (44767, False, False),
        (44768, False, True),
        # A history the true rule would fold, with the estimate not yet clear:
        (14334, True, False),
        (34919, False, False),
    ):
        assert fold_cost.fold_pays_estimated(tokens, warm=warm) is expected


@pytest.mark.parametrize("warm", [True, False])
@pytest.mark.parametrize("real_over_estimate", [0.787, 0.82, 0.905, 1.0, 1.3])
def test_no_estimate_the_gate_folds_on_is_a_real_history_that_loses(
    warm, real_over_estimate
):
    """Whatever the estimate's bias, down to the worst measured, a history the
    gate folds is one the true rule folds (a low estimate only folds later)."""
    start = fold_cost.break_even_estimated_tokens(warm=warm)
    for estimated in range(start, start + 2000):
        assert fold_cost.fold_pays_estimated(estimated, warm=warm)
        assert fold_cost.fold_pays(int(estimated * real_over_estimate), warm=warm)


def test_the_compaction_prompt_forbids_tools_the_fold_still_offers():
    # The wake-shaped fold keeps the tools so its prefix matches the wake's;
    # the prompt must say not to use them (a call is refused and costs a second,
    # cold request).
    assert "Do not call any tool" in " ".join(COMPACTION_PROMPT.split())


# -- smarter-dev's retention sweep is the backstop for a Postgres-only row -------

FIXTURES = Path(__file__).parent / "fixtures"
# A history this worker produced (note pair, a wake with thinking, a tool call
# and its return, a second wake). smarter-dev carries the same file and pins the
# same hex in its own test: the two repos' checksum code is compared on it.
WORKER_HISTORY_CHECKSUM = (
    "e14aa95fd6271ee4f90b457cc36808183f4863d4f16e0e4bdc819797a4ac77c7"
)
NOTE_PAIR_CHECKSUM = "09109bc7d760a797586cd87c5a945023f8c468d0e2f4fa9208a1684d2e6af6cb"
EMPTY_CHECKSUM = "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"


def worker_history() -> list[dict]:
    return json.loads((FIXTURES / "worker_history_v1.json").read_text())


def test_the_shared_fixture_pins_the_checksum_both_repos_compute():
    history = worker_history()
    assert history_checksum(history) == WORKER_HISTORY_CHECKSUM
    # What the scrub keeps: the leading note pair, or nothing.
    assert history_checksum(history[:2]) == NOTE_PAIR_CHECKSUM
    assert history_checksum([]) == EMPTY_CHECKSUM
    assert (
        oldest_verbatim_at(history)
        == datetime(2026, 11, 30, 9, 0, tzinfo=UTC).timestamp()
    )
    assert oldest_verbatim_at(history[:2]) is None


@pytest.mark.parametrize("kept", [2, 0])
async def test_a_scrubbed_postgres_only_row_loads_with_a_valid_checksum(world, kept):
    """smarter-dev rewrote the row (leading note pair, or ``[]``), bumped its
    revision and recomputed the checksum; Redis has nothing."""
    scrubbed = worker_history()[:kept]
    world.api.durable[GUILD] = build_snapshot(GUILD, scrubbed, revision=8)

    snapshot = await world.repository.load(GUILD)

    assert snapshot.revision == 8
    assert snapshot.history == scrubbed
    assert VERBATIM not in json.dumps(snapshot.history)
    # And it is cached for the next wake.
    assert json.loads(await world.redis.get(history_key(GUILD)))["revision"] == 8


async def test_a_save_refused_after_a_scrub_keeps_the_live_redis_history(world):
    """The scrub bumps Postgres from R to R+1. The worker, still holding R in
    Redis, saves R+1: Postgres refuses it. The refusal must not make the worker
    reload the scrubbed row over its live history."""
    first = await world.save([*turn(ago(60))])
    await world.writer.flush(GUILD)
    assert world.api.durable[GUILD].revision == first.revision == 1
    # smarter-dev's retention sweep: the note pair only, revision + 1.
    world.api.durable[GUILD] = build_snapshot(
        GUILD, worker_history()[:2], revision=first.revision + 1
    )
    attempts = len(world.api.put_attempts)

    live = [*turn(ago(60)), *turn(ago(30), "nia: the vet is open late")]
    second = await world.save(live, revision=first.revision)
    await world.writer.flush(GUILD)

    assert second.revision == 2
    # One refused attempt, no retry loop, nothing dirty left behind.
    assert len(world.api.put_attempts) == attempts + 1
    assert world.writer._dirty == {}
    # Redis keeps the live history; Postgres keeps the scrubbed row.
    stored = json.loads(await world.redis.get(history_key(GUILD)))
    assert stored["revision"] == 2
    assert "the vet is open late" in json.dumps(stored["history"])
    assert world.api.durable[GUILD].history == worker_history()[:2]
    assert (await world.repository.load(GUILD)).history == dump(live)

    # The next save (R+2) is the one Postgres takes.
    third = await world.save(live, revision=second.revision)
    await world.writer.flush(GUILD)
    assert third.revision == 3
    assert world.api.durable[GUILD].revision == 3
    assert "the vet is open late" in json.dumps(world.api.durable[GUILD].history)


async def test_a_fold_after_a_scrub_leaves_redis_folded_and_nothing_loops(world):
    first = await world.save([*turn(ago(AGE_FOLD_AT.total_seconds() + 60))])
    await world.writer.flush(GUILD)
    world.api.durable[GUILD] = build_snapshot(
        GUILD, worker_history()[:2], revision=first.revision + 1
    )
    attempts = len(world.api.put_attempts)

    assert await world.compactor().sweep_once() == {GUILD: "folded (aged)"}
    await world.writer.flush(GUILD)

    assert len(world.api.put_attempts) == attempts + 1
    assert world.writer._dirty == {}
    assert VERBATIM not in json.dumps(await world.stored())
    assert await world.redis.zscore(HISTORY_AGE_INDEX_KEY, GUILD) is None
