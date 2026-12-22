"""Compare both source trees in an isolated pod. Only the model is live."""

import asyncio
import json
import logging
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
)

from proactive_agent.contracts import ScheduledWake

CASES = {
    "once": "I'm testing your fix for the build race. It takes twenty minutes. Could you check back here in 25 minutes even if it's quiet? No need to say anything if it's fixed.",
    "regular": "We're trying your idea of daily build triage for this week's release. Could you check this channel every 24 hours for the next four days, starting in 24 hours, even if nobody posts? Only chime in if the build is red.",
    "cancel": "The release is out and build triage is over. Please stop all those daily build checks you set up, including tomorrow's.",
    "chat": "morning! what's your favorite keyboard shortcut?",
}


class LocalAPI(FakeAPI):
    def __init__(self):
        super().__init__(max_images=0)
        self.pending = {}
        self.events = []

    async def schedule_wake(self, guild_id, payload):
        assert guild_id == GUILD and payload["channel_id"] == CHANNEL
        interval = payload.get("repeat_every_seconds")
        count = payload.get("repeat_count")
        self.events.append(["schedule", payload.get("delay_seconds"), interval, count])
        series = {}
        if interval:
            series = {
                "repeat_every_seconds": interval,
                "runs_left": count or 100,
                "run_id": uuid4(),
            }
        row = ScheduledWake(
            id=uuid4(),
            guild_id=GUILD,
            channel_id=CHANNEL,
            attempts=0,
            note=payload["note"],
            due_at=datetime.fromisoformat(payload["at"])
            if "at" in payload
            else datetime.now(UTC) + timedelta(seconds=payload["delay_seconds"]),
            **series,
        )
        self.pending[row.id] = row
        return row

    async def list_scheduled_wakes(self, guild_id):
        assert guild_id == GUILD
        self.events.append(["list", len(self.pending)])
        return list(self.pending.values())

    async def cancel_scheduled_wake(self, guild_id, key):
        assert guild_id == GUILD
        found = self.pending.pop(key, None) is not None
        self.events.append(["cancel", found])
        return found


async def main():
    logging.disable(logging.CRITICAL)
    model = build_model(AGENT_MODEL)
    for name, text in CASES.items():
        if name != "cancel":
            api = LocalAPI()
            channel = Channel()
            runner = KimiAgentRunner(
                agent=build_proactive_agent(
                    model,
                    system_prompt=build_guild_agent_system_prompt(
                        bot_display_name="Smarter Dev",
                        bot_user_id=BOT,
                        guild_name="Eval Guild",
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
                deps_factory=lambda api=api, **kw: ProactiveDeps(
                    guild_id=GUILD, discord=FakeDiscord(), api=api, **kw
                ),
            )
        api.events.clear()
        msg = channel.add("nia", f"<@{BOT}> {text}")
        try:
            result = await engine.wake(
                notifications=(envelope(msg, channel.env()),),
                dropped=0,
                enabled_channels={CHANNEL: "general"},
                instruction_stores={
                    CHANNEL: InstructionStore(
                        seed="Wake for direct mentions and replies."
                    )
                },
                channel_envs={CHANNEL: channel.env()},
                full_brief_preamble="You are in #general, channel_id " + CHANNEL,
            )
        except Exception as error:
            print(
                json.dumps(
                    {
                        "case": name,
                        "error": type(error).__name__,
                        "usage": runner.unreported_usage,
                    }
                ),
                flush=True,
            )
            raise SystemExit(1) from None
        print(
            json.dumps(
                {
                    "case": name,
                    "usage": result.usage_by_model,
                    "tools": runner.last_tool_calls,
                    "events": api.events,
                    "pending": len(api.pending),
                }
            ),
            flush=True,
        )
        for response in result.responses:
            channel.add("bot", response.content)


if __name__ == "__main__":
    asyncio.run(main())
