"""The idle fold sends the history the last wake left in Claude's cache (#660):
a whole worker's wake, then the fold, both read off the wire."""

from __future__ import annotations

import json
import time

from claude_fakes import (
    ClaudeServer,
    cache_controls,
    text_reply,
    thinking_blocks,
    tool_reply,
)
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, UserPromptPart
from selective_fixture import (
    CHANNEL,
    GUILD,
    NIA_TEXT,
    discord_records,
    mention_envelope,
)
from test_saved_channel_names import (
    NIA,
    OTHER,
    POST,
    UNRELATED,
    channels,  # noqa: F401 (fixture)
    header,
    post_by_nia,
    text_channel,
)
from worker_harness import Guild

from proactive_agent import models
from proactive_agent.agent import COMPACTION_PROMPT, wake_shaped_summary
from proactive_agent.idle import IDLE_WINDOW, IdleHistoryCompactor
from proactive_agent.keys import legacy_history_key
from proactive_agent.parity import build_proactive_agent
from proactive_agent.queue import RedisWakeQueue

TITLE = "Borrow checker help"
# Enough history for a warm fold to pay (fold_cost).
PADDING = "we talked about lifetimes. " * 4000
THOUGHT = {"type": "thinking", "thinking": "", "signature": "signed"}


def claude_reply(text: str) -> dict:
    reply = text_reply(text)
    return {**reply, "content": [THOUGHT, *reply["content"]]}


def unmarked(messages: list[dict]) -> list[dict]:
    """The messages without their cache breakpoints, which move."""
    return json.loads(
        json.dumps(messages),
        object_hook=lambda d: {k: v for k, v in d.items() if k != "cache_control"},
    )


async def woken_guild(monkeypatch, channels):  # noqa: F811
    """A guild under a member rule after one wake by Claude, whose history
    names a text channel and nia's post."""
    channels[OTHER] = text_channel(OTHER, "alpha")
    channels[POST] = post_by_nia(POST, TITLE)
    read = tool_reply("channel_history", {"channel_id": CHANNEL})
    server = ClaudeServer(
        [
            {**read, "content": [THOUGHT, *read["content"]]},
            claude_reply("stayed quiet"),
            claude_reply("NOTE"),
        ]
    )
    monkeypatch.setattr(models, "anthropic_api_key", lambda: "unused")
    monkeypatch.setattr(models, "AnthropicProvider", lambda **_: server.provider())
    guild = Guild(discord_records())
    brief = "\n".join(
        f"{header(channel_id, name)} [10:00 UTC, mode_change] Mode changed."
        for channel_id, name in ((OTHER, "alpha"), (POST, TITLE))
    )
    history = [ModelRequest(parts=[UserPromptPart(f"{brief}\n{PADDING}")])]
    await guild.redis.set(
        legacy_history_key(GUILD), ModelMessagesTypeAdapter.dump_json(history)
    )
    await guild.set_list(user_ids=[UNRELATED])
    worker = await guild.worker()
    agent = build_proactive_agent(
        models.build_model("claude-opus-5-6"), system_prompt="s"
    )
    worker.runtime.engine.agent_runner.agent = agent
    await worker.wake(mention_envelope())
    return guild, worker, agent, server


async def fold(guild, worker, agent) -> str:
    async def summarize(guild_id, messages, warm):
        return await wake_shaped_summary(agent, messages, warm=warm)

    repository = worker.runtime.history_repository
    compactor = IdleHistoryCompactor(
        guild.redis,
        RedisWakeQueue(guild.redis, consumer_name="test"),
        repository,
        worker.writer,
        summarize=summarize,
        api=guild.api,
        model_id="claude-opus-5-6",
        discord=worker.discord,
        blocked_users=guild.blocked,
        clock=lambda: time.time() + IDLE_WINDOW.total_seconds() + 1,
    )
    outcome = await compactor.compact_guild(GUILD)
    await worker.stop()
    return outcome


async def test_a_warm_fold_under_a_rule_sends_what_the_wake_sent(
    monkeypatch,
    channels,  # noqa: F811
):
    guild, worker, agent, server = await woken_guild(monkeypatch, channels)

    assert await fold(guild, worker, agent) == "folded"

    _, wake, folded = server.requests
    for key in wake.keys() - {"messages"}:
        assert folded[key] == wake[key], key
    sent = unmarked(folded["messages"])
    assert sent[: len(wake["messages"])] == unmarked(wake["messages"])
    reply, prompt = sent[len(wake["messages"]) :]
    assert reply["role"] == "assistant"
    assert prompt["content"][-1]["text"] == COMPACTION_PROMPT
    assert header(OTHER, "alpha") in json.dumps(sent)
    assert cache_controls(folded)


async def test_a_rule_added_after_the_wake_hides_messages_and_titles_and_folds_cold(
    monkeypatch,
    channels,  # noqa: F811
):
    guild, worker, agent, server = await woken_guild(monkeypatch, channels)
    await guild.set_list(user_ids=[UNRELATED, NIA])

    await fold(guild, worker, agent)

    folded = server.requests[-1]
    body = json.dumps(folded)
    assert len(server.requests) == 3
    assert NIA_TEXT in json.dumps(server.requests[1])
    assert NIA_TEXT not in body
    assert TITLE not in body
    assert header(OTHER, "alpha") in body
    assert not cache_controls(folded)
    # Signed over the history as it was, so not replayed after the edit.
    assert not thinking_blocks(folded)
