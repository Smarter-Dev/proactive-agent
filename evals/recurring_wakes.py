"""Compare the bounded and open-ended workers in an isolated pod.

Only the model is live. The old worker sees the remaining finite count
its server would have returned for a series with no explicit end.
"""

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
from proactive_agent.scheduled import wake_brief

CASES = {
    "once": "I'm testing your fix for the build race. It takes twenty minutes. Could you check back here in 25 minutes even if it's quiet? No need to say anything if it's fixed.",
    "regular": "We're trying your idea of daily build triage for this week's release. Could you check this channel every 24 hours for the next four days, starting in 24 hours, even if nobody posts? Only chime in if the build is red.",
    "cancel": "The release is out and build triage is over. Please stop all those daily build checks you set up, including tomorrow's.",
    "ongoing": "Can you check the channel for failed nightly deploys every 24 hours starting tomorrow, even when it's quiet? This is ongoing, with no end date. Only speak if there's a problem.",
    "stop": "Please stop your daily checks of the temporary build bridge. We still use it but we're taking over monitoring ourselves.",
    "obsolete": "Final migration report: the temporary build bridge has been permanently decommissioned. Its last job completed, the machines have been recycled and all builds now use the new platform.",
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
        due = (
            datetime.fromisoformat(payload["at"])
            if "at" in payload
            else datetime.now(UTC) + timedelta(seconds=payload["delay_seconds"])
        )
        series = {}
        if interval:
            series = {"repeat_every_seconds": interval, "run_id": uuid4()}
            if "first_due_at" in ScheduledWake.model_fields:
                series.update(first_due_at=due, runs_left=count)
            else:
                series["runs_left"] = count or 90
        row = ScheduledWake(
            id=uuid4(),
            guild_id=GUILD,
            channel_id=CHANNEL,
            attempts=0,
            note=payload["note"],
            due_at=due,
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
                deps_factory=lambda api=api, **kw: ProactiveDeps(
                    guild_id=GUILD, discord=FakeDiscord(), api=api, **kw
                ),
            )
        brief = ""
        if name in {"stop", "obsolete"}:
            now = datetime.now(UTC)
            row = await api.schedule_wake(
                GUILD,
                {
                    "channel_id": CHANNEL,
                    "note": "Review the latest channel updates for failures on the temporary build bridge while it is in use.",
                    "at": (now - timedelta(days=10)).isoformat(),
                    "repeat_every_seconds": 86400,
                },
            )
            row.due_at = now
            row.attempts = 1
            if row.runs_left:
                row.runs_left -= 10
            # Simulate an already leased run, with new information in history.
            brief = wake_brief(row, now)
            channel.add("nia", text if name == "obsolete" else f"<@{BOT}> {text}")
            notifications = ()
        else:
            msg = channel.add("nia", f"<@{BOT}> {text}")
            notifications = (envelope(msg, channel.env()),)
        api.events.clear()
        try:
            result = await engine.wake(
                notifications=notifications,
                scheduled_brief=brief,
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
