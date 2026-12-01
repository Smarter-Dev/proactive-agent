"""Fixtures shared by the privacy purge tests."""

from __future__ import annotations

import asyncio
import json

import pytest
from purge_fakes import (
    CHANNEL,
    GUILD,
    FakeAPI,
    dump,
    raw_history_with_target,
    watch_addendum,
)

from proactive_agent.history import GuildHistoryRepository, build_snapshot
from proactive_agent.keys import legacy_history_key, ownership_key


@pytest.fixture
async def world(redis_client):
    """A guild the worker owns, with the target in every store."""
    api = FakeAPI()
    api.addenda[GUILD] = {CHANNEL: watch_addendum()}
    raw = dump(raw_history_with_target())
    api.durable[GUILD] = build_snapshot(GUILD, raw[:2], revision=2)
    await redis_client.set(ownership_key(GUILD), "external")
    await redis_client.set(legacy_history_key(GUILD), json.dumps(raw))
    await GuildHistoryRepository(redis_client, api).cache(
        build_snapshot(GUILD, raw, revision=3)
    )
    yield api
    await asyncio.sleep(0)


@pytest.fixture(autouse=True)
def fold_always_pays(monkeypatch):
    """The idle sweep's cost gate (fold_cost) skips the tiny histories these
    tests fold; test_fold_timing.py tests the gate itself with the real one."""
    monkeypatch.setattr(
        "proactive_agent.idle.fold_pays_estimated", lambda *_a, **_k: True
    )
