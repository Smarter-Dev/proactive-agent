"""Both identities of the bot: the existing one and Qubit (smarter-dev #596).

The cases live in ``fixtures/qubit_identity_cases.json``, of which smarter-dev
holds an identical copy, so both repositories answer them the same way.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest
from purge_fakes import CHANNEL, GUILD
from pydantic import ValidationError
from selective_fixture import privacy_list

from proactive_agent.agent import build_guild_agent_system_prompt
from proactive_agent.bot_identities import BotIdentities, snowflake_time
from proactive_agent.config import Settings
from proactive_agent.discord import DiscordREST
from proactive_agent.message_privacy import addressed_to_bot
from proactive_agent.types import BlockedMessage

FIXTURE = Path(__file__).parent / "fixtures" / "qubit_identity_cases.json"
# Changing the cases means changing this in smarter-dev and proactive-agent.
FIXTURE_SHA256 = "7a04af3cdb8652e1cb7d6181e5d2489802be3411bdb28b0f9362ff16e69fd30c"
SHARED = json.loads(FIXTURE.read_text())
IDS = SHARED["ids"]
OLD, QUBIT, MEMBER = IDS["existing_bot"], IDS["qubit"], IDS["member"]
CASES = [pytest.param(case, id=case["name"]) for case in SHARED["cases"]]


def settings(label: str) -> Settings:
    return Settings(_env_file=None, **SHARED["settings"][label])


def identities(label: str) -> BotIdentities:
    configured = settings(label)
    return BotIdentities(
        OLD, configured.qubit_user_id or None, configured.qubit_switched_at
    )


def record(case: dict, *, preview: bool = True) -> dict:
    """The case's message as Discord returns it."""
    message, reply = case["message"], case["message"]["reply"]
    raw = {
        "id": message["id"],
        "type": 19 if reply else 0,
        "timestamp": snowflake_time(message["id"]).isoformat(),
        "author": {"id": MEMBER, "username": "kai"},
        "content": message["text"],
        "mentions": [{"id": i, "username": "someone"} for i in message["mentions"]],
    }
    if reply:
        raw["message_reference"] = {"message_id": reply["id"], "channel_id": CHANNEL}
        if preview and reply["author_id"]:
            raw["referenced_message"] = replied_to(reply)
    return raw


def replied_to(reply: dict) -> dict:
    return {
        "id": reply["id"],
        "type": 0,
        "timestamp": snowflake_time(reply["id"]).isoformat(),
        "author": {"id": reply["author_id"], "username": "someone"},
        "content": "the message replied to",
        "mentions": [],
    }


def discord(label: str, blocked, records: dict[str, dict]) -> DiscordREST:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/users/@me"):
            return httpx.Response(200, json={"id": OLD, "username": "smarter-bot"})
        if path.endswith("/roles"):
            return httpx.Response(200, json=[])
        found = records.get(path.rsplit("/", 1)[1])
        if found is None:
            return httpx.Response(404, json={"code": 10008})
        return httpx.Response(200, json=found)

    configured = settings(label)
    return DiscordREST(
        bot_token="t",
        api_base="https://discord.test/api/v10",
        transport=httpx.MockTransport(handler),
        blocked_users=blocked,
        qubit_user_id=configured.qubit_user_id or None,
        qubit_switched_at=configured.qubit_switched_at,
    )


def test_the_cases_are_the_ones_smarter_dev_runs():
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == FIXTURE_SHA256


@pytest.mark.parametrize("case", CASES)
def test_which_messages_address_the_bot(case):
    reply = case["message"]["reply"]

    addressed = addressed_to_bot(
        record(case), identities(case["settings"]), reply and reply["author_id"]
    )

    assert addressed is case["addressed"]


@pytest.mark.parametrize("mode", ["all messages", "replies and mentions only", "out"])
@pytest.mark.parametrize("preview", [True, False], ids=["preview", "looked up"])
@pytest.mark.parametrize("case", CASES)
async def test_what_discord_reads_reach_the_model(case, preview, mode):
    listing = {
        "all messages": {},
        "replies and mentions only": {"directed_only_user_ids": [MEMBER]},
        "out": {"user_ids": [MEMBER]},
    }[mode]
    blocked, _api = await privacy_list(**listing)
    raw = record(case, preview=preview)
    records = {raw["id"]: raw}
    reply = case["message"]["reply"]
    if reply and reply["author_id"]:
        records[reply["id"]] = replied_to(reply)
    client = discord(case["settings"], blocked, records)
    await client.identify()

    message = await client.fetch_message(CHANNEL, raw["id"], guild_id=GUILD)
    await client.close()

    readable = mode == "all messages" or (
        mode == "replies and mentions only" and case["addressed"]
    )
    assert isinstance(message, BlockedMessage) is not readable
    if readable:
        # What the ledger saves with the text.
        assert message.addressed_to_bot is case["addressed"]


@pytest.mark.parametrize("label", ["unset", "test channels", "switched"])
async def test_a_reply_to_a_message_that_addresses_qubit_keeps_its_marker(label):
    """kai is on "replies and mentions only" and mentioned Qubit; nia replies."""
    blocked, _api = await privacy_list(directed_only_user_ids=[MEMBER])
    kai = SHARED["cases"][0]["message"] | {
        "text": f"<@{QUBIT}> hi",
        "mentions": [QUBIT],
    }
    raw = record({"message": kai | {"id": str(int(kai["id"]) + 1), "mentions": []}})
    raw |= {
        "type": 19,
        "author": {"id": IDS["other"], "username": "nia"},
        "message_reference": {"message_id": kai["id"], "channel_id": CHANNEL},
        "referenced_message": record({"message": kai}),
    }
    client = discord(label, blocked, {raw["id"]: raw})
    await client.identify()

    message = await client.fetch_message(CHANNEL, raw["id"], guild_id=GUILD)
    await client.close()

    assert message.reply_to_id == (None if label == "unset" else kai["id"])


@pytest.mark.parametrize("unknown", ["", None, "not an id", 0, -5, 1 << 64])
def test_an_unknown_time_is_not_before_the_cutoff(unknown):
    switched = identities("switched")

    assert snowflake_time(unknown) is None
    assert not switched.mention_counts([OLD], unknown, "a pinging reply")
    assert not switched.mention_counts([OLD], unknown, None)
    assert switched.mention_counts([OLD], unknown, f"<@{OLD}> hi")
    assert not switched.reply_counts(OLD, unknown)
    # Qubit has no cutoff, so its time does not matter.
    assert switched.mention_counts([QUBIT], unknown, None)
    assert switched.reply_counts(QUBIT, unknown)


@pytest.mark.parametrize("label", ["unset", "test channels", "switched"])
def test_own_messages_are_recognised_under_both_ids(label):
    bot = identities(label)

    assert bot.is_me(OLD) and bot.is_me(int(OLD))
    assert bot.is_me(QUBIT) is (label != "unset")
    assert not bot.is_me(MEMBER) and not bot.is_me(None) and not bot.is_me("")


def test_before_identify_nobody_is_taken_for_the_existing_bot():
    bot = BotIdentities(None)

    assert not bot.is_me(None) and not bot.is_me("None")
    assert not bot.mention_counts([OLD], "1", f"<@{OLD}>")
    assert not bot.reply_counts(None, "1")


@pytest.mark.parametrize("label", ["unset", "test channels", "switched"])
def test_what_the_system_prompt_says_about_the_two_ids(label):
    expected = SHARED["prompt_identity"][label]
    identity = identities(label).for_prompt("smarter-bot")

    assert {name: getattr(identity, name) for name in expected} == expected

    prompt = build_guild_agent_system_prompt(
        bot_display_name=identity.name,
        bot_user_id=identity.user_id,
        identity_note=identity.note,
        guild_name="Smarter Dev",
        guild_id="3",
    )
    assert prompt.startswith(f"You are {expected['name']}, a member of the Smarter Dev")
    assert f"messages.{expected['note']} One guild-wide" in prompt


def test_with_nothing_configured_the_prompt_is_the_one_id_prompt():
    identity = identities("unset").for_prompt("smarter-bot")
    plain = {
        "bot_display_name": "smarter-bot",
        "bot_user_id": OLD,
        "guild_name": "S",
        "guild_id": "3",
    }

    assert identity.note == ""
    prompt = build_guild_agent_system_prompt(**plain, identity_note=identity.note)
    assert prompt == build_guild_agent_system_prompt(**plain)
    assert "Qubit" not in prompt


def test_blank_and_absent_settings_are_the_same():
    absent = Settings(_env_file=None)

    assert (absent.qubit_user_id, absent.qubit_switched_at) == ("", None)
    assert settings("unset").qubit_switched_at is None


@pytest.mark.parametrize(
    "bad",
    [
        {"qubit_user_id": "Qubit"},
        {"qubit_user_id": f"{QUBIT} "},
        {"qubit_user_id": "0" * 18},
        {"qubit_switched_at": "2026-12-28T18:00:00Z"},  # no Qubit id
        {"qubit_user_id": QUBIT, "qubit_switched_at": "2026-12-28T18:00:00"},
        {"qubit_user_id": QUBIT, "qubit_switched_at": "soon"},
    ],
)
def test_a_half_configured_identity_stops_startup(bad):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **bad)
