"""Run with PYTHONPATH pointing at either source tree, in an isolated pod.

Only the agent model is live. The Discord channel, application and time jump
are synthetic. Print individual request usage for the cost record.
"""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from member_stance import (
    AGENT_MODEL,
    BOT,
    CHANNEL,
    GUILD,
    AgentEngine,
    Channel,
    FakeAPI,
    FakeDiscord,
    InstructionStore,
    KimiAgentRunner,
    ProactiveDeps,
    SkimRunner,
    build_guild_agent_system_prompt,
    build_model,
    build_proactive_agent,
    envelope,
    tool_calls_since,
)


class LocalAPI(FakeAPI):
    reminder = None

    async def list_scheduled_wakes(self, guild_id):
        return [self.reminder] if self.reminder else []

    async def schedule_wake(self, guild_id, payload):
        from proactive_agent.contracts import ScheduledWake

        assert guild_id == GUILD and payload["channel_id"] == CHANNEL
        self.reminder = ScheduledWake(
            id=uuid4(),
            guild_id=GUILD,
            channel_id=CHANNEL,
            note=payload["note"],
            attempts=0,
            due_at=(
                datetime.fromisoformat(payload["at"])
                if "at" in payload
                else datetime.now(UTC) + timedelta(seconds=payload["delay_seconds"])
            ),
        )
        return self.reminder


async def main():
    api = LocalAPI(max_images=0)
    discord = FakeDiscord()
    channel = Channel()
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
    engine = AgentEngine(
        agent_runner=runner,
        skim=SkimRunner(model),
        agent_model_id=AGENT_MODEL,
        skim_model_id=AGENT_MODEL,
        deps_factory=lambda **kw: ProactiveDeps(
            guild_id=GUILD, discord=discord, api=api, **kw
        ),
    )
    instructions = InstructionStore(seed="Wake for direct mentions and replies.")
    channel.add(
        "bot",
        "Try the single-worker build first to test that race. I'll check back once the build has had time to run.",
    )
    msg = channel.add(
        "nia",
        f"<@{BOT}> good call, running that build now. It'll take 20 minutes. Can you check back here in 25 minutes even if the channel stays quiet? If I've already posted the fix by then no need to ping me.",
    )

    async def turn(notifications, brief=""):
        start = len(runner.history)
        try:
            result = await engine.wake(
                notifications=notifications,
                dropped=0,
                enabled_channels={CHANNEL: "general"},
                instruction_stores={CHANNEL: instructions},
                channel_envs={CHANNEL: channel.env()},
                full_brief_preamble="You are in #general, channel_id " + CHANNEL,
                **({"scheduled_brief": brief} if brief else {}),
            )
        except Exception as error:
            print(
                json.dumps(
                    {"error": type(error).__name__, "usage": runner.unreported_usage}
                )
            )
            raise SystemExit(1) from None
        print(
            json.dumps(
                {
                    "brief": brief,
                    "model": AGENT_MODEL,
                    "usage": result.usage_by_model,
                    "tools": tool_calls_since(runner.history, start),
                    "decision": result.details["agent"]["note"],
                    "sent": [r.content for r in result.responses],
                }
            ),
            flush=True,
        )
        for response in result.responses:
            channel.add("bot", response.content)

    await turn((envelope(msg, channel.env()),))
    if api.reminder:
        from proactive_agent.scheduled import wake_brief

        wake = api.reminder.model_copy(update={"attempts": 1})
        api.reminder = None
        channel.add(
            "nia",
            "Fixed it, the shared temp filename was the race. Builds are green again!",
        )
        await turn((), wake_brief(wake, wake.due_at + timedelta(hours=3, minutes=12)))


if __name__ == "__main__":
    asyncio.run(main())
