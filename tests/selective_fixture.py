"""One addressed-only member's mixed channel history, as Discord returns it.

Kai allows only messages addressed to the bot. Of kai's five messages only
the real @mention and the no-ping reply to the bot may reach the model; the
aside with a file, the reply to nia and the plain follow-up may not.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from uuid import uuid4

import fakeredis.aioredis
import httpx
from purge_fakes import BYSTANDER, CHANNEL, GUILD, TARGET, FakeAPI
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from proactive_agent.blocked_users import BlockedUsers
from proactive_agent.contracts import BlockedUsersList, NotificationEnvelope
from proactive_agent.discord import DiscordREST
from proactive_agent.environment import ChannelEnvironment

BOT = "999999999999999999"
KAI = TARGET
NIA = BYSTANDER

ASIDE = "810000000000000001"
MENTION = "810000000000000002"
BOT_ANSWER = "810000000000000003"
NO_PING_REPLY = "810000000000000004"
NIA_QUESTION = "810000000000000005"
REPLY_TO_NIA = "810000000000000006"
FOLLOW_UP = "810000000000000007"

ASIDE_TEXT = "side note, my landlord is evicting me"
ASIDE_FILE = "lease_scan.pdf"
MENTION_TEXT = f"<@{BOT}> can you explain async generators?"
BOT_ANSWER_TEXT = "They yield values lazily."
NO_PING_TEXT = "thanks, that cleared it up"
NIA_TEXT = "anyone going to the meetup?"
REPLY_TO_NIA_TEXT = "yes, I will bring my sister"
FOLLOW_UP_TEXT = "also my phone number changed\nit is 555-0100 now"

ALLOWED_TEXTS = (MENTION_TEXT, NO_PING_TEXT)
HIDDEN_TEXTS = (
    ASIDE_TEXT,
    ASIDE_FILE,
    REPLY_TO_NIA_TEXT,
    "my phone number changed",
    "555-0100",
)


def _author(user_id: str) -> dict:
    names = {KAI: "kai_rs", NIA: "nia", BOT: "smarter"}
    return {"id": user_id, "username": names[user_id], "bot": user_id == BOT}


def _message(message_id: str, minute: int, author: str, content: str, **extra):
    return {
        "id": message_id,
        "type": 0,
        "timestamp": f"2026-12-18T10:{minute:02d}:00.000000+00:00",
        "author": _author(author),
        "content": content,
        "mentions": [],
        "mention_everyone": False,
        **extra,
    }


def discord_records() -> dict[str, dict]:
    """Every message by id, with Discord's reply previews embedded."""
    bot_answer = _message(BOT_ANSWER, 3, BOT, BOT_ANSWER_TEXT)
    nia_question = _message(NIA_QUESTION, 5, NIA, NIA_TEXT)
    records = [
        _message(
            ASIDE,
            1,
            KAI,
            ASIDE_TEXT,
            attachments=[{"filename": ASIDE_FILE, "url": "https://cdn.test/x"}],
        ),
        _message(MENTION, 2, KAI, MENTION_TEXT, mentions=[_author(BOT)]),
        bot_answer,
        _message(
            NO_PING_REPLY,
            4,
            KAI,
            NO_PING_TEXT,
            type=19,
            message_reference={"message_id": BOT_ANSWER, "channel_id": CHANNEL},
            referenced_message=bot_answer,
        ),
        nia_question,
        _message(
            REPLY_TO_NIA,
            6,
            KAI,
            REPLY_TO_NIA_TEXT,
            type=19,
            mentions=[_author(NIA)],
            message_reference={"message_id": NIA_QUESTION, "channel_id": CHANNEL},
            referenced_message=nia_question,
        ),
        _message(FOLLOW_UP, 7, KAI, FOLLOW_UP_TEXT, mention_everyone=True),
    ]
    return {record["id"]: record for record in records}


def without_reply_previews(records: dict[str, dict]) -> dict[str, dict]:
    """The same messages with Discord's embedded previews left out."""
    return {
        message_id: {
            key: value for key, value in record.items() if key != "referenced_message"
        }
        for message_id, record in records.items()
    }


class FakeDiscordServer:
    """A Discord REST stand-in serving the fixture, counting each request."""

    def __init__(self, records: dict[str, dict] | None = None):
        self.records = records if records is not None else discord_records()
        self.requests: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.requests.append(path)
        prefix = f"/api/v10/channels/{CHANNEL}/messages"
        if path == "/api/v10/users/@me":
            return httpx.Response(200, json=_author(BOT))
        if path == f"/api/v10/guilds/{GUILD}/roles":
            return httpx.Response(200, json=[])
        if path == prefix:
            newest_first = sorted(self.records.values(), key=lambda r: r["id"])[::-1]
            before = request.url.params.get("before")
            if before:
                newest_first = [r for r in newest_first if int(r["id"]) < int(before)]
            after = request.url.params.get("after")
            if after:
                newest_first = [r for r in newest_first if int(r["id"]) > int(after)]
            limit = int(request.url.params.get("limit", 50))
            return httpx.Response(200, json=newest_first[:limit])
        if path.startswith(prefix + "/"):
            record = self.records.get(path.rsplit("/", 1)[1])
            if record is None:
                return httpx.Response(404, json={"code": 10008})
            return httpx.Response(200, json=record)
        raise AssertionError(path)

    def client(self, blocked_users, **kwargs) -> DiscordREST:
        return DiscordREST(
            bot_token="t",
            api_base="https://discord.test/api/v10",
            transport=httpx.MockTransport(self.handler),
            blocked_users=blocked_users,
            **kwargs,
        )


class ListAPI(FakeAPI):
    async def get_blocked_users(self):
        return BlockedUsersList.model_validate(await super().get_blocked_users())


async def privacy_list(**listing) -> tuple[BlockedUsers, ListAPI]:
    """A loaded list; change ``api.blocked`` and refresh to switch it."""
    api = ListAPI()
    api.blocked = {"revision": 1, "user_ids": [], **listing}
    blocked = BlockedUsers(api, fakeredis.aioredis.FakeRedis())
    assert await blocked.refresh()
    return blocked, api


async def switch_list(blocked: BlockedUsers, api: ListAPI, **listing) -> None:
    api.blocked = {
        "revision": api.blocked["revision"] + 1,
        "user_ids": [],
        **listing,
    }
    assert await blocked.refresh()


async def stored_channel_read(blocked, *, ledgered: bool = True) -> list[dict]:
    """A saved wake that read the whole channel while ``blocked`` applied."""
    discord = FakeDiscordServer().client(blocked)
    await discord.identify()
    env = ChannelEnvironment(
        visible=await discord.channel_history(CHANNEL, guild_id=GUILD),
        bot_user_id=BOT,
    )
    await discord.close()
    transcript = env.render_ledgered(env.visible)
    history = [
        ModelResponse(
            parts=[ToolCallPart("channel_history", {"channel_id": CHANNEL}, "c1")]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    "channel_history",
                    transcript.text,
                    "c1",
                    metadata=transcript.metadata() if ledgered else None,
                )
            ]
        ),
    ]
    return json.loads(ModelMessagesTypeAdapter.dump_json(history))


def tool_return(history: list[dict]) -> dict:
    return history[1]["parts"][0]


# When the watcher wrote its summaries: after every fixture message.
SUMMARY_TIME = datetime(2026, 12, 18, 10, 30, tzinfo=UTC)
SUMMARY_TEXT = "kai asked about async generators and thanked the bot"
ASIDE_SUMMARY_TEXT = "kai mentioned an eviction and a lease scan"

MENTION_BODY = (
    f"You were @mentioned by kai_rs (username kai_rs, id {KAI}) in message "
    f"id={MENTION} (sent_at=2026-12-18T10:02:00Z):\n> {MENTION_TEXT}"
)
NO_PING_BODY = (
    f"kai_rs (username kai_rs, id {KAI}) replied to your message "
    f"id={BOT_ANSWER} (sent_at=2026-12-18T10:03:00Z) with message "
    f"id={NO_PING_REPLY} (sent_at=2026-12-18T10:04:00Z):\n> {NO_PING_TEXT}"
)


def envelope(
    kind: str,
    body: str,
    message_ids: tuple[str, ...] = (),
    *,
    sources: tuple[str, ...] = (),
    created_at: datetime = SUMMARY_TIME,
    wakes: bool = True,
) -> NotificationEnvelope:
    """A notification as the bot queues it for the fixture channel."""
    return NotificationEnvelope(
        schema_version=1,
        notification_id=uuid4(),
        guild_id=GUILD,
        channel_id=CHANNEL,
        channel_name="general",
        kind=kind,
        created_at=created_at,
        body=body,
        message_ids=message_ids,
        source_message_ids=sources,
        wakes=wakes,
        passive=False,
        watcher_usage={},
        trace_id=uuid4(),
    )


def mention_envelope() -> NotificationEnvelope:
    return envelope("mention", MENTION_BODY, (MENTION,))


def no_ping_envelope() -> NotificationEnvelope:
    return envelope("reply_to_bot", NO_PING_BODY, (NO_PING_REPLY,))


def summary_envelope(
    relevant: tuple[str, ...],
    sources: tuple[str, ...],
    *,
    text: str = SUMMARY_TEXT,
    kind: str = "watcher_summary",
) -> NotificationEnvelope:
    body = f"Watcher summary: {text} (relevant message ids: {', '.join(relevant)})"
    return envelope(kind, body, relevant, sources=sources)


# -- wake briefs saved before ledgers ----------------------------------------


def legacy_brief(*notification_lines: str) -> list[dict]:
    """A wake brief stored without a ledger, as older workers and the
    embedded bot saved it."""
    brief = "\n".join(
        [
            "NOTIFICATIONS since your last wake (oldest first):",
            *notification_lines,
            "",
            "YOUR WATCH INSTRUCTIONS BY CHANNEL:",
            "- none set",
        ]
    )
    history = [ModelRequest(parts=[UserPromptPart(brief)])]
    return json.loads(ModelMessagesTypeAdapter.dump_json(history))


def brief_text(history: list[dict]) -> str:
    return history[0]["parts"][0]["content"]


LEGACY_SUMMARY = (
    f"[#general, channel_id={CHANNEL}] [10:30 UTC, watcher_summary] Watcher "
    f"summary: {ASIDE_SUMMARY_TEXT} (relevant message ids: {ASIDE})"
)
LEGACY_MENTION = f"[#general, channel_id={CHANNEL}] [10:02 UTC, mention] {MENTION_BODY}"
LEGACY_NIA_MENTION = (
    f"[#general] [10:05 UTC, mention] You were @mentioned by nia (username nia, "
    f"id {NIA}) in message id={NIA_QUESTION} (sent_at=2026-12-18T10:05:00Z):\n"
    f"> {NIA_TEXT}\n> second line"
)
LEGACY_NO_PING = (
    f"[#general, channel_id={CHANNEL}] [10:04 UTC, reply_to_bot] {NO_PING_BODY}"
)
LEGACY_MODE = "[#general] [10:40 UTC, mode_change] Monitoring mode changed to active."
