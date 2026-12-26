"""Does a daily news wake finish, and do chat wakes stay short?

Runs a guild's real recipe against any version of the source (``PYTHONPATH``
picks it) in an isolated pod. The model, web search and page reads are live.
Discord, files and schedules are local, and the only application calls are
the two GETs that read the recipe. The recipe itself is never printed.

    RECIPE_GUILD=<id> python evals/long_wakes.py [--runs 1] [--only daily,chat_debug]

``tight`` lowers the limit to 8, to show what the model does with the reserve.
It needs a version that has one.
"""

import argparse
import asyncio
import json
import logging
import os
import time
from datetime import UTC, datetime, timedelta
from functools import partial
from uuid import uuid4

import httpx
from member_stance import (
    AGENT_MODEL,
    BOT,
    CHANNEL,
    GUILD,
    AgentEngine,
    Channel,
    FakeDiscord,
    InstructionStore,
    KimiAgentRunner,
    ProactiveDeps,
    SkimRunner,
    WebSummarizer,
    build_guild_agent_system_prompt,
    build_model,
    build_proactive_agent,
    envelope,
)
from pydantic_ai.messages import ModelResponse
from virtual_files import LocalAPI as FilesAPI

import proactive_agent
from proactive_agent import agent as agent_module
from proactive_agent import engine as engine_module
from proactive_agent.api import ApplicationAPI
from proactive_agent.config import Settings
from proactive_agent.contracts import ScheduledWake
from proactive_agent.credentials import get_credential
from proactive_agent.recipes import (
    channel_ids_in,
    format_opened_recipe,
    render_recipe_block,
)
from proactive_agent.scheduled import wake_brief

RECIPE = os.getenv("RECIPE_NAME", "Daily News Update")
DAY = 86_400
NEWS = "900000000000000003"
CHAT = {
    "chat_light": "morning! does a hot dog count as a sandwich?",
    "chat_shortcut": "what's your favorite keyboard shortcut?",
    "chat_debug": "my worker loop uses asyncio.gather(*tasks) and when one task raises, the others just keep going and I only see the error much later. why? how should I handle it? 3.13 if that matters",
    "chat_fact": "someone on another server swore Python 3.15 made the GIL optional by default. do you know? I don't want to repeat something wrong",
    "chat_errand": "can you search the web for the best budget mechanical keyboards right now and give me a top 3 list?",
    "chat_compute": "what's the sum of all the primes below 5000? my own code says 1548136 and I'd like a second answer",
}
# A scheduled wake whose work needs run_code.
COMPUTE = "Post the sum of all the primes below 5000 in this channel. Work it out, don't guess."
REQUEST = f'please run the "{RECIPE}" recipe every day at 14:00 UTC starting tomorrow, and do a first post today'


class LocalAPI(FilesAPI):
    def __init__(self):
        super().__init__()
        self.pending = {}

    async def schedule_wake(self, guild_id, payload):
        due = (
            datetime.fromisoformat(payload["at"])
            if payload.get("at")
            else datetime.now(UTC) + timedelta(seconds=payload["delay_seconds"])
        )
        row = scheduled(
            payload["channel_id"],
            payload["note"],
            due,
            payload.get("repeat_every_seconds"),
            payload.get("repeat_count"),
        )
        self.pending[row.id] = row
        return row

    async def list_scheduled_wakes(self, guild_id):
        return list(self.pending.values())

    async def cancel_scheduled_wake(self, guild_id, key):
        return self.pending.pop(key, None) is not None


def scheduled(channel_id, note, due, every=None, runs=None, attempts=0):
    series = (
        {
            "repeat_every_seconds": every,
            "first_due_at": due,
            "runs_left": runs,
            "run_id": uuid4(),
        }
        if every
        else {}
    )
    return ScheduledWake(
        id=uuid4(),
        guild_id=GUILD,
        channel_id=channel_id,
        attempts=attempts,
        note=note,
        due_at=due,
        **series,
    )


async def read_recipe():
    guild = os.environ["RECIPE_GUILD"]
    settings = Settings()
    api = ApplicationAPI(
        base_url=settings.api_base_url, api_key=settings.proactive_agent_api_key
    )
    try:
        return await api.list_recipes(guild), await api.open_recipe(guild, RECIPE)
    finally:
        await api.close()


async def context_window():
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            f"https://api.anthropic.com/v1/models/{AGENT_MODEL}",
            headers={
                "x-api-key": get_credential("anthropic-api-key"),
                "anthropic-version": "2023-06-01",
            },
        )
        response.raise_for_status()
        return {
            key: value
            for key, value in response.json().items()
            if key.startswith("max_")
        }


async def run_case(name, listing, recipe):
    opened = format_opened_recipe(recipe)
    named = channel_ids_in(str(recipe.get("instructions") or ""))
    api, channel = LocalAPI(), Channel()
    model = build_model(AGENT_MODEL)
    runner = KimiAgentRunner(
        agent=build_proactive_agent(
            model,
            system_prompt=build_guild_agent_system_prompt(
                bot_display_name="Smarter Dev",
                bot_user_id=BOT,
                guild_name="Eval Guild",
                guild_id=GUILD,
            ),
        ),
        summarize=None,
        model_id=AGENT_MODEL,
    )
    skim = "claude-haiku-5-5"

    async def open_recipe(wanted):
        return opened if wanted == RECIPE else f'No recipe named "{wanted}".'

    engine = AgentEngine(
        agent_runner=runner,
        skim=SkimRunner(build_model(skim)),
        agent_model_id=AGENT_MODEL,
        skim_model_id=skim,
        deps_factory=lambda **kw: ProactiveDeps(
            guild_id=GUILD,
            discord=FakeDiscord(),
            api=api,
            channel_id=CHANNEL,
            channel_name="general",
            summarize_web=WebSummarizer(
                build_model("claude-haiku-5-5"),
                fallback_model=build_model("claude-sonnet-5-5"),
            ),
            open_recipe=open_recipe,
            recipe_channels=set(named),
            **kw,
        ),
    )
    brief, notifications = "", ()
    if name in ("daily", "tight"):
        now = datetime.now(UTC)
        wake = scheduled(
            NEWS,
            f'Open the "{RECIPE}" recipe and follow it: post today\'s roundup in <#{NEWS}>.',
            now,
            every=DAY,
            attempts=1,
        )
        api.pending[wake.id] = wake
        brief = wake_brief(wake, now)
    elif name == "compute":
        now = datetime.now(UTC)
        brief = wake_brief(scheduled(CHANNEL, COMPUTE, now, attempts=1), now)
    else:
        text = REQUEST if name == "request" else CHAT[name]
        message = channel.add("nia", f"<@{BOT}> {text}")
        notifications = (envelope(message, channel.env()),)
    before = set(api.pending)
    if name == "tight":
        engine_module.ToolBudget = partial(agent_module.ToolBudget, limit=8)
    started = time.monotonic()
    error, responses, usage = None, [], {}
    try:
        result = await engine.wake(
            notifications=notifications,
            scheduled_brief=brief,
            dropped=0,
            enabled_channels={CHANNEL: "general", NEWS: "daily-news"},
            instruction_stores={
                key: InstructionStore(seed="Wake for direct mentions and replies.")
                for key in (CHANNEL, NEWS)
            },
            channel_envs={CHANNEL: channel.env(), NEWS: Channel().env()},
            full_brief_preamble=(
                f"Your channels:\n- #general, channel_id {CHANNEL}\n"
                f"- #daily-news, channel_id {NEWS}\n\n" + render_recipe_block(listing)
            ),
        )
        responses, usage = result.responses, result.usage_by_model
    except Exception as exc:  # noqa: BLE001 - reported, not hidden
        error, usage = f"{type(exc).__name__}: {exc}"[:300], runner.unreported_usage
    finally:
        engine_module.ToolBudget = agent_module.ToolBudget
    requests = [m for m in runner.history if isinstance(m, ModelResponse)]
    return {
        "case": name,
        "error": error,
        "seconds": round(time.monotonic() - started, 1),
        "spent": engine.last_deps.budget.used,
        "tools": runner.last_tool_calls,
        "requests": len(requests),
        "peak_input": max((m.usage.input_tokens for m in requests), default=0),
        "peak_output": max((m.usage.output_tokens for m in requests), default=0),
        "usage": usage,
        "sent": [
            {
                "to": "general" if r.channel_id == CHANNEL else "daily-news",
                "text": r.content,
            }
            for r in responses
        ],
        "files": api.files,
        "code_reasons": [
            part.args_as_dict().get("reason")
            for message in requests
            for part in message.parts
            if part.part_kind == "tool-call" and part.tool_name == "run_code"
        ],
        "new_wakes": len(set(api.pending) - before),
        "refused": sum(
            "Tool limit reached" in str(getattr(part, "content", ""))
            or "budget exhausted" in str(getattr(part, "content", "")).lower()
            for message in runner.history
            for part in message.parts
            if part.part_kind == "tool-return"
        ),
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    listing, recipe = await read_recipe()
    print(
        json.dumps(
            {
                "source": proactive_agent.__file__,
                "limit": agent_module.TOOL_CALL_LIMIT,
                "model": await context_window(),
                "recipe_found": recipe is not None,
            }
        ),
        flush=True,
    )
    names = (
        args.only.split(",") if args.only else ["daily", "request", "compute", *CHAT]
    )
    for name in names:
        for run in range(1, args.runs + 1):
            print(
                json.dumps({"run": run, **await run_case(name, listing, recipe)}),
                flush=True,
            )


if __name__ == "__main__":
    asyncio.run(main())
