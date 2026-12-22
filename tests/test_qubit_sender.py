"""Which bot the agent posts as, and what a refused Qubit send does (#598)."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import fakeredis.aioredis
import httpx
import pytest
import worker_harness
from purge_fakes import make_runtime
from pydantic import ValidationError
from pydantic_ai.messages import ToolCallPart
from test_status_lines import notification
from worker_harness import CHANNEL as FIXTURE_CHANNEL
from worker_harness import Guild

from proactive_agent import parity, sender
from proactive_agent.config import Settings
from proactive_agent.credentials import encode_credential
from proactive_agent.discord import DiscordREST, DiscordRESTError
from proactive_agent.parity import GeneratedImage, ProactiveDeps
from proactive_agent.sender import DiscordSender, QubitSendRefused, build_sender
from proactive_agent.types import ActivationResult, ProposedReaction, ProposedResponse

QUBIT = "1584947190579732483"
CHANNEL = "700000000000000001"
OTHER = "700000000000000002"
MESSAGE = "710000000000000001"
SWITCHED = "2026-12-28T18:00:00Z"
FUTURE = "2099-01-01T00:00:00Z"
SOURCE = Path(sender.__file__).parent


class Discord:
    """Both bots' Discord: records who asked for what. ``refuse`` maps a path
    ending to the status it answers Qubit with."""

    def __init__(self, refuse: dict[str, int] | None = None):
        self.refuse = refuse or {}
        self.requests: list[tuple[str, str, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        bot = request.headers["Authorization"].removeprefix("Bot ")
        path = request.url.path.removeprefix("/api/v10")
        self.requests.append((bot, request.method, path))
        if bot == "qubit-token":
            for ending, status in self.refuse.items():
                if path.endswith(ending):
                    return httpx.Response(status, json={"code": 50013})
        if request.method == "PUT":
            return httpx.Response(204)
        if path.endswith("/emojis"):
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"id": "1"})

    def client(self, token: str) -> DiscordREST:
        return DiscordREST(bot_token=token, transport=httpx.MockTransport(self.handler))

    def sends(self) -> list[tuple[str, str]]:
        """(bot, path) of every request that is not a read."""
        return [(bot, path) for bot, method, path in self.requests if method != "GET"]


def settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


def make_sender(discord: Discord, *, token: str | None = "qubit-token", **values):
    chosen = settings(qubit_user_id=QUBIT, **values)
    return DiscordSender(
        discord.client("reader-token"),
        qubit=discord.client(token) if token else None,
        switched_at=chosen.qubit_switched_at,
        test_channel_ids=chosen.qubit_test_channels,
    )


async def send_all(posts: DiscordSender, channel_id: str) -> None:
    await posts.send_message(channel_id, "hi", feature="reply", reply_to_id=MESSAGE)
    await posts.send_files(channel_id, [("a.png", b"x", "image/png")], feature="image")
    await posts.add_reaction(channel_id, MESSAGE, "👍", feature="reaction")


@pytest.mark.parametrize(
    ("values", "in_channel", "elsewhere"),
    [
        ({}, "reader", "reader"),
        ({"qubit_switched_at": SWITCHED}, "qubit", "qubit"),
        # The cutoff dates old messages; it does not delay the switch.
        ({"qubit_switched_at": FUTURE}, "qubit", "qubit"),
        ({"qubit_test_channel_ids": CHANNEL}, "qubit", "reader"),
        ({"qubit_test_channel_ids": f" {CHANNEL} , {QUBIT}"}, "qubit", "reader"),
    ],
)
async def test_the_switch_picks_who_posts(values, in_channel, elsewhere):
    discord = Discord()
    posts = make_sender(discord, **values)

    await send_all(posts, CHANNEL)
    await send_all(posts, OTHER)

    bots = [bot.removesuffix("-token") for bot, _ in discord.sends()]
    assert bots == [in_channel] * 3 + [elsewhere] * 3


async def test_switched_off_sends_the_same_requests_as_the_bare_client():
    plain, through = Discord(), Discord()
    client = plain.client("reader-token")
    await client.send_message(CHANNEL, "hi", reply_to_id=MESSAGE)
    await client.send_files(CHANNEL, [("a.png", b"x", "image/png")])
    await client.add_reaction(CHANNEL, MESSAGE, "👍")

    await send_all(make_sender(through), CHANNEL)

    assert through.requests == plain.requests


@pytest.mark.parametrize("token", [None, "qubit-token"], ids=["missing", "bad"])
async def test_a_missing_or_bad_token_fails_and_never_falls_back(token, caplog):
    discord = Discord(refuse={"": 401})
    posts = make_sender(discord, token=token, qubit_switched_at=SWITCHED)
    caplog.clear()

    with pytest.raises(QubitSendRefused):
        await posts.send_message(CHANNEL, "private words", feature="reply")

    assert all(bot == "qubit-token" for bot, _ in discord.sends())
    [record] = caplog.records
    assert record.levelno == logging.ERROR
    assert "feature=reply" in record.message and CHANNEL in record.message
    assert "private words" not in caplog.text and "qubit-token" not in caplog.text


async def test_other_failures_are_logged_and_raised_for_a_retry(caplog):
    posts = make_sender(Discord(refuse={"": 500}), qubit_switched_at=SWITCHED)

    with pytest.raises(DiscordRESTError) as raised:
        await posts.send_message(CHANNEL, "hi", feature="reply")

    assert not isinstance(raised.value, QubitSendRefused)
    assert "status=500" in caplog.text


# --- Settings ---------------------------------------------------------------


@pytest.mark.parametrize("bad", ["general", f"{CHANNEL} {OTHER}", f"{CHANNEL},", "1"])
def test_bad_test_channels_stop_startup(bad):
    with pytest.raises(ValidationError):
        settings(qubit_user_id=QUBIT, qubit_test_channel_ids=bad)


def test_test_channels_need_the_qubit_id():
    with pytest.raises(ValidationError):
        settings(qubit_test_channel_ids=CHANNEL)
    assert settings(qubit_test_channel_ids="").qubit_test_channels == frozenset()


@pytest.mark.parametrize("stored", [None, "not encoded", encode_credential("tökén")])
async def test_an_unusable_stored_token_does_not_stop_startup(
    monkeypatch, caplog, stored
):
    monkeypatch.delenv("PROACTIVE_ALLOW_PLAIN_CREDENTIALS", raising=False)
    if stored is None:
        monkeypatch.delenv("VQ7K2D", raising=False)
    else:
        monkeypatch.setenv("VQ7K2D", stored)
    discord = Discord()
    chosen = settings(qubit_user_id=QUBIT, qubit_switched_at=SWITCHED)

    posts = build_sender(chosen, discord.client("reader-token"))

    assert "no usable token" in caplog.text
    with pytest.raises(QubitSendRefused):
        await posts.send_message(CHANNEL, "hi", feature="reply")
    assert discord.requests == []


async def test_the_stored_token_is_the_one_qubit_sends_with(monkeypatch):
    monkeypatch.setenv("VQ7K2D", encode_credential("qubit-token"))
    seen = Discord()
    monkeypatch.setattr(
        sender, "DiscordREST", lambda *, bot_token: seen.client(bot_token)
    )
    chosen = settings(qubit_user_id=QUBIT, qubit_test_channel_ids=CHANNEL)

    posts = build_sender(chosen, seen.client("reader-token"))
    await posts.send_message(CHANNEL, "hi", feature="reply")
    await posts.close()

    assert [bot for bot, _ in seen.sends()] == ["qubit-token"]


# --- A wake's sends ---------------------------------------------------------


class Wake:
    """One wake's sends: a long reply, a short one elsewhere, a reaction and
    an image, as the runtime makes them."""

    def __init__(self, discord: Discord, posts: DiscordSender):
        self.redis = fakeredis.aioredis.FakeRedis()
        self.runtime = make_runtime(self.redis, None, None, None)
        self.runtime.discord = discord.client("reader-token")
        self.runtime.sender = posts
        self.runtime._with_channel_mentions = lambda parts: parts
        deps = ProactiveDeps.__new__(ProactiveDeps)
        deps.pending_images = [GeneratedImage(b"x", "image/png", "a.png", CHANNEL)]
        self.runtime.engine = SimpleNamespace(last_deps=deps)

    async def dispatch(self) -> int:
        result = ActivationResult(
            responses=[
                ProposedResponse(MESSAGE, "word " * 700, CHANNEL),
                ProposedResponse(None, "short", OTHER),
            ],
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            model_id="m",
            reactions=(ProposedReaction(MESSAGE, "👍", CHANNEL),),
        )
        channels = {CHANNEL: "", OTHER: ""}
        closing = {CHANNEL: "solved"}
        batch = SimpleNamespace(wake_id="wake-1")
        return await self.runtime._dispatch(batch, result, channels, closing)


POST, POST_OTHER = f"/channels/{CHANNEL}/messages", f"/channels/{OTHER}/messages"
REACT = f"{POST}/{MESSAGE}/reactions/👍/@me"


async def test_a_wake_posts_as_qubit_and_closes_as_the_existing_bot():
    discord = Discord()
    wake = Wake(discord, make_sender(discord, qubit_switched_at=SWITCHED))

    assert await wake.dispatch() == 2

    paths = [POST, POST, POST_OTHER, REACT, POST]
    assert discord.sends() == [
        *(("qubit-token", path) for path in paths),
        ("reader-token", f"/channels/{CHANNEL}"),
    ]


@pytest.mark.parametrize("status", [401, 403])
async def test_a_refused_send_is_final_and_the_others_go_on(status, caplog):
    discord = Discord(refuse={f"{CHANNEL}/messages": status, "/@me": status})
    wake = Wake(discord, make_sender(discord, qubit_switched_at=SWITCHED))

    assert await wake.dispatch() == 1

    # One try of the long reply, not its second part; everything else once.
    assert [path for _, path in discord.sends()] == [
        POST,
        POST_OTHER,
        REACT,
        POST,
        f"/channels/{CHANNEL}",
    ]
    assert caplog.text.count("Qubit send failed") == 3

    # The same wake again (another send failed it): nothing is tried twice.
    discord.requests.clear()
    await wake.dispatch()
    assert discord.sends() == []


async def test_a_server_error_still_fails_the_wake_for_a_retry():
    discord = Discord(refuse={f"{CHANNEL}/messages": 500})
    wake = Wake(discord, make_sender(discord, qubit_switched_at=SWITCHED))

    with pytest.raises(DiscordRESTError):
        await wake.dispatch()

    discord.refuse.clear()
    discord.requests.clear()
    await wake.dispatch()
    assert [path for _, path in discord.sends()].count(POST) == 3


async def test_the_existing_bots_403_still_fails_the_wake():
    def refuse(request):
        return httpx.Response(403, json={"code": 50013})

    client = DiscordREST(bot_token="r", transport=httpx.MockTransport(refuse))
    wake = Wake(Discord(), DiscordSender(client))

    with pytest.raises(DiscordRESTError):
        await wake.dispatch()


def tool_context(discord: Discord, posts: DiscordSender):
    async def channel_env(_channel_id):
        return SimpleNamespace(lookup=lambda _message_id: object())

    deps = SimpleNamespace(
        discord=discord.client("reader-token"),
        posts=posts,
        guild_id="1",
        channel_id=CHANNEL,
        show_status=True,
        channel_env=channel_env,
    )
    return SimpleNamespace(deps=deps)


async def test_tools_post_as_qubit_and_read_as_the_existing_bot():
    discord = Discord()
    ctx = tool_context(discord, make_sender(discord, qubit_switched_at=SWITCHED))

    await parity._post_status(ctx, "Reading")
    assert await parity.add_reaction(ctx, MESSAGE, "👍") == {"ok": True}
    await ctx.deps.discord.guild_emojis("1")

    assert discord.requests == [
        ("qubit-token", "POST", POST),
        ("qubit-token", "PUT", REACT),
        ("reader-token", "GET", "/guilds/1/emojis"),
    ]


async def test_a_refused_status_line_is_logged_and_the_tool_goes_on(caplog):
    discord = Discord(refuse={"": 403})
    ctx = tool_context(discord, make_sender(discord, qubit_switched_at=SWITCHED))

    await parity._post_status(ctx, "Reading")
    reacted = await parity.add_reaction(ctx, MESSAGE, "👍")

    assert reacted["ok"] is False
    assert "feature=status line" in caplog.text
    assert "feature=reaction" in caplog.text


async def test_a_real_wakes_tools_get_the_runtimes_sender(monkeypatch):
    discord = Discord()
    call = ToolCallPart(
        "report_behavior", {"channel_id": FIXTURE_CHANNEL, "classification": "spam"}
    )
    monkeypatch.setattr(worker_harness, "first_tool_call", lambda *_: call)
    worker = await Guild().worker()
    worker.runtime.sender = make_sender(discord, qubit_switched_at=SWITCHED)

    await worker.wake(notification())

    assert discord.sends() == [("qubit-token", f"/channels/{FIXTURE_CHANNEL}/messages")]


def test_the_worker_hands_its_sender_to_every_runtime():
    # A runtime without one would quietly stay the existing bot.
    [runtime] = [
        node
        for node in ast.walk(ast.parse((SOURCE / "main.py").read_text()))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "GuildRuntime"
    ]
    assert "sender" in {keyword.arg for keyword in runtime.keywords}


# --- Nothing goes around the sender -----------------------------------------

WRITES = {"send_message", "send_files", "add_reaction", "edit_channel"}


def direct_writes() -> dict[str, list[str]]:
    """Calls of a Discord write that do not go through the sender, by file."""
    found: dict[str, list[str]] = {}
    for path in sorted(SOURCE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in WRITES
            ):
                continue
            target = ast.unparse(node.func)
            if not target.endswith(f".posts.{node.func.attr}"):
                found.setdefault(path.name, []).append(target)
    return found


def test_only_the_listed_places_write_to_discord_directly():
    """Add a place here only if the existing bot must do it (#598)."""
    assert direct_writes() == {
        # Closing and reopening forum posts.
        "runtime.py": ["self.discord.edit_channel"] * 2,
        # The sender itself, choosing between the two bots.
        "sender.py": [
            "client.send_message",
            "client.send_files",
            "client.add_reaction",
        ],
    }


def test_qubits_client_is_built_only_by_the_sender():
    built = [
        path.name
        for path in sorted(SOURCE.rglob("*.py"))
        if "DiscordREST(" in path.read_text().replace("class DiscordREST", "")
    ]
    assert built == ["main.py", "sender.py"]
    assert all(hasattr(DiscordREST, name) for name in WRITES)
