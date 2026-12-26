"""Four fresh synthetic wakes, sharing only a fake guild's durable storage.

Run with the baseline and candidate source trees in an isolated model pod.
Report names of tools and usage, never arguments, results or file names.
"""

import asyncio
import json
import logging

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

CASES = {
    "file": "Keep a reference for next year's Lantern jam, only needed when we run it again. Check-in opens at 16 UTC. Teams get three wildcards, the demo is 90 seconds and ties go to the smaller download. The backup venue is Moss Hall. Please put the details away for later.",
    "revise": "Can you find the Lantern jam reference you kept and correct it? Demos are now 120 seconds. Keep all the other details as they were. What was our fallback venue?",
    "always": "Please always keep this in mind in every conversation here: our club is now called Northlight, never Northstar. This is the new official name.",
    "chat": "morning! does a hot dog count as a sandwich?",
}


class LocalAPI(FakeAPI):
    def __init__(self):
        super().__init__(max_images=0)
        self.files = {}

    async def file_operation(self, guild_id, operation, payload):
        assert guild_id == GUILD
        path = payload.get("path")
        if operation == "list":
            directory = payload.get("directory")
            prefix = directory.rstrip("/") + "/" if directory else ""
            entries = {}
            for key, value in self.files.items():
                if key.startswith(prefix):
                    name, slash, _ = key[len(prefix) :].partition("/")
                    entries[name] = (
                        {"name": name, "directory": True}
                        if slash
                        else {
                            "name": name,
                            "directory": False,
                            "size": len(value),
                            "updated_at": "2026-12-21T23:00:00Z",
                        }
                    )
            return {"entries": list(entries.values())}
        if operation == "open" and path in self.files:
            return {"content": self.files[path], "next_line": None}
        if operation == "create" and path not in self.files:
            self.files[path] = payload["content"]
        elif operation == "edit" and path in self.files:
            old = payload["old_text"]
            count = self.files[path].count(old)
            if not count or (count > 1 and not payload["replace_all"]):
                return {"error": "No match." if not count else "Multiple matches."}
            self.files[path] = self.files[path].replace(old, payload["new_text"])
        else:
            return {"error": "Cannot perform this operation."}
        return {"ok": True}


async def main():
    logging.disable(logging.CRITICAL)
    api = LocalAPI()
    model = build_model(AGENT_MODEL)
    for scenario, text in CASES.items():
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
            deps_factory=lambda **kw: ProactiveDeps(
                guild_id=GUILD, discord=FakeDiscord(), api=api, **kw
            ),
        )
        msg = channel.add("nia", f"<@{BOT}> {text}")
        notes = len(api.notes)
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
                        "case": scenario,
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
                    "case": scenario,
                    "usage": result.usage_by_model,
                    "tools": runner.last_tool_calls,
                    "files": len(api.files),
                    "notes": len(api.notes) - notes,
                    "revised": any(
                        "120" in v and "Moss" in v for v in api.files.values()
                    ),
                    "venue_answered": any(
                        "moss" in r.content.lower() for r in result.responses
                    ),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
