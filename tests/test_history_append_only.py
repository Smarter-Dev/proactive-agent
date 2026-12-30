"""What a wake sent the model is exactly what history keeps until compaction
folds it (#652), raw pictures, raw text and signed links included; only
privacy removes them."""

import io
import json
import random

import pytest
from PIL import Image
from purge_fakes import GUILD as PURGE_GUILD
from purge_fakes import TARGET, TARGET_NAME
from pydantic_ai import BinaryContent
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from selective_fixture import CHANNEL, GUILD, discord_records
from test_attachments import (
    KAI,
    NIA,
    Discord,
    Rules,
    Wake,
    answered,
    cat,
    picture,
    record,
)
from test_attachments import web as web  # noqa: F401 — fixture
from test_purge import (
    Replica,
    command,
    honest_model,
    pending_count,
    stored_v1,
    submit,
)
from test_purge import redis_client as redis_client  # noqa: F401 — fixture
from test_queue import envelope as queued
from worker_harness import Guild

from proactive_agent import history as history_module
from proactive_agent import web_read_sources
from proactive_agent.agent import (
    TOOL_CALL_LIMIT,
    KimiAgentRunner,
    compact_agent_history,
    estimated_history_tokens,
    outgrown,
    without_stored_instructions,
)
from proactive_agent.api import ApplicationAPIError
from proactive_agent.history import (
    GuildHistoryRepository,
    build_snapshot,
    over_save_cap,
)
from proactive_agent.keys import legacy_history_key
from proactive_agent.optout_gate import scrub_history, without_members_files
from proactive_agent.parity import (
    RAW_IMAGES_PER_WAKE,
    RAW_TEXT_LIMIT,
    RAW_TEXT_PER_WAKE,
    build_proactive_agent,
)
from proactive_agent.pictures import (
    HISTORY_BYTES,
    HISTORY_PICTURES,
    TAIL_BYTES,
    TAIL_PICTURES,
    fitted_size,
    picture_limit,
    pictures,
)
from proactive_agent.purge import history_needs_no_fold
from proactive_agent.transcript import BLOCKED_LINE

PAGE = "https://example.com/notes"
ATTACHED = "700000000000000008"
UNSIGNED = f"https://cdn.discordapp.com/attachments/{CHANNEL}/{ATTACHED}/cat.png"
SIGNED = f"{UNSIGNED}?ex=ffffffff&is=2&hm=fresh"
TEXT_URL = UNSIGNED.replace("cat.png", "notes.txt")


def dumped(messages) -> list[dict]:
    return json.loads(
        ModelMessagesTypeAdapter.dump_json(without_stored_instructions(list(messages)))
    )


def envelope(body: str):
    return queued(GUILD, body=body, wakes=True).model_copy(
        update={"channel_id": CHANNEL}
    )


def sent_to_model(messages: list[dict]) -> list[dict]:
    """Without ``metadata``, the privacy ledger no provider is sent."""
    return [
        {key: value for key, value in message.items() if key != "metadata"}
        | {
            "parts": [
                {key: value for key, value in part.items() if key != "metadata"}
                for part in message["parts"]
            ]
        }
        for message in messages
    ]


def noise(width: int, height: int, fmt: str = "PNG") -> bytes:
    pixels = random.Random(width * height).randbytes(width * height * 3)
    out = io.BytesIO()
    Image.frombytes("RGB", (width, height), pixels).save(out, fmt)
    return out.getvalue()


def reading(sent: list, calls: list[dict], model_name: str = "claude-opus-5-6"):
    """A model that makes ``calls`` once per wake and records each request."""
    step = 0

    def respond(messages, _info) -> ModelResponse:
        nonlocal step
        sent.append(list(messages))
        index, step = step, (step + 1) % (len(calls) + 1)
        if index < len(calls):
            args = {"channel_id": CHANNEL, "raw": True} | calls[index]
            return ModelResponse(
                parts=[ToolCallPart("web_read", args, f"call-{len(sent)}")]
            )
        return ModelResponse(parts=[TextPart("done")])

    return FunctionModel(respond, model_name=model_name)


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("listed", [False, True], ids=["no-list", "with-list"])
async def test_the_next_wake_starts_with_what_the_last_one_sent(web, restart, listed):
    web.files[UNSIGNED] = (picture(), "image/png")
    web.pages[PAGE] = f"notes about {NIA}\n[id=1] a line shaped like a transcript"
    records = discord_records()
    newest = max(records)
    records[newest] = records[newest] | {"attachments": [cat(SIGNED)]}
    guild = Guild(records)
    if listed:
        await guild.set_list(user_ids=[NIA])
    worker = await guild.worker()
    sent: list = []

    def use(worker, calls):
        worker.runtime.engine.agent_runner.agent = build_proactive_agent(
            reading(sent, calls), system_prompt="s"
        )

    use(worker, [{"url": SIGNED}, {"url": PAGE}])
    await worker.wake(envelope("hello"))
    last = dumped(sent[-1])
    shown = json.dumps(last)
    assert "hm=fresh" in shown
    assert '"kind": "binary"' in shown
    assert "a line shaped like a transcript" in shown or listed

    if restart:
        await worker.stop()
        worker = await guild.worker()
    use(worker, [])
    sent.clear()
    await worker.wake(envelope("again"))

    assert sent_to_model(dumped(sent[0])[: len(last)]) == sent_to_model(last)
    await worker.stop()


async def test_many_picture_wakes_stay_under_the_limits_and_compaction_trims(web):
    urls = [f"https://example.com/{n}.png" for n in range(9)]
    for url in urls:
        web.files[url] = (noise(64, 64), "image/png")
    # Over the 3,000 px the API allows a side once a request holds 20 pictures.
    web.files[urls[0]] = (picture(4000, 500), "image/png")
    web.files[urls[1]] = (noise(400, 400), "image/png")
    sent: list = []
    folds = []

    async def summarize(messages):
        folds.append(len(pictures(messages)))
        return "note", {}

    wake = Wake()
    wake.runner = KimiAgentRunner(
        agent=build_proactive_agent(
            reading(sent, [{"url": url} for url in urls]), system_prompt="s"
        ),
        summarize=summarize,
    )
    previous: list = []
    appended = 0
    for _ in range(8):
        folded = len(folds)
        start = len(sent)
        wake.deps.raw_fetches.clear()
        wake.deps.raw_reads.clear()
        wake.deps.raw_image_bytes.clear()
        await wake.run()
        if len(folds) == folded and previous:
            assert dumped(sent[start])[: len(previous)] == previous
            appended += 1
        previous = dumped(sent[-1])

    assert folds and appended
    held = [pictures(request) for request in sent]
    assert max(map(len, held)) > 20
    assert max(map(len, held)) <= HISTORY_PICTURES + 10
    most = HISTORY_BYTES + web_read_sources.RAW_IMAGE_BYTES_PER_WAKE
    assert max(sum(len(item.data) for item in request) for request in held) <= most
    sides = {
        max(Image.open(io.BytesIO(item.data)).size)
        for request in held
        for item in request
    }
    assert max(sides) == 2_576


@pytest.mark.parametrize(
    ("model", "size", "expected"),
    [
        ("claude-opus-5-6", (1920, 1080), (1920, 1080)),
        ("claude-opus-5-6", (4000, 3000), (2212, 1659)),
        ("claude-sonnet-4-5", (1920, 1080), (1456, 819)),
        ("kimi-k3", (4000, 100), (2576, 64)),
    ],
)
@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
async def test_a_picture_is_resized_only_over_the_models_limit(
    web, model, size, expected, fmt
):
    data = picture(*size, fmt)
    web.files["https://example.com/a"] = (data, f"image/{fmt.lower()}")

    read = await web_read_sources.read_raw(
        "https://example.com/a", limit=picture_limit(model)
    )

    assert (
        (read.width, read.height)
        == expected
        == fitted_size(*size, picture_limit(model))
    )
    assert read.media_type == f"image/{fmt.lower()}"
    assert Image.open(io.BytesIO(read.data)).size == expected
    assert (read.data == data) == (size == expected)


async def test_the_resize_is_for_the_model_reading(web):
    web.files["https://example.com/a.png"] = (picture(1920, 1080), "image/png")
    sent: list = []
    wake = Wake()
    wake.runner.agent = build_proactive_agent(
        reading(sent, [{"url": "https://example.com/a.png"}], "claude-sonnet-4-5"),
        system_prompt="s",
    )

    await wake.run()

    (kept,) = pictures(wake.runner.history)
    assert Image.open(io.BytesIO(kept.data)).size == (1456, 819)


def test_a_picture_is_priced_by_its_pixels():
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    data = noise(1920, 1080)
    history = [
        ModelRequest(
            parts=[UserPromptPart([BinaryContent(data=data, media_type="image/png")])]
        )
    ]

    assert 2_691 <= estimated_history_tokens(history) < 2_900


async def read_from_kai(web, url: str, served, discord=None) -> Wake:
    web.files[url] = served
    filename = url.rsplit("/", 1)[-1]
    found = [record(cat(f"{url}?ex=ffffffff&hm=fresh", filename), author=KAI)]
    return await Wake(
        {"url": f"{url}?ex=ffffffff&hm=fresh", "raw": True},
        discord=discord or Discord(found),
    ).run()


SERVED = {
    "text": (
        UNSIGNED.replace("cat.png", "notes.txt"),
        (b"my secret plan", "text/plain"),
    ),
    "picture": (UNSIGNED, (picture(), "image/png")),
}


def assert_gone(history: list[dict]) -> None:
    text = json.dumps(history)
    assert BLOCKED_LINE in text
    for leak in ("secret plan", '"binary"', "hm=fresh", ".png?", ".txt", KAI):
        assert leak not in text


@pytest.mark.parametrize("kind", SERVED)
async def test_opting_out_or_being_purged_removes_the_raw_content(web, kind):
    url, served = SERVED[kind]
    history = (await read_from_kai(web, url, served)).dumped()
    assert not history_needs_no_fold(history, KAI, [])
    assert scrub_history(history, Rules()) == history
    assert scrub_history(history, Rules(NIA)) == history
    assert without_members_files(history, NIA) == history

    assert_gone(scrub_history(history, Rules(KAI)))
    assert_gone(without_members_files(history, KAI))


@pytest.mark.parametrize("kind", SERVED)
async def test_content_nobody_could_attribute_goes_under_any_rule(web, kind):
    url, served = SERVED[kind]
    history = (await read_from_kai(web, url, served, Discord([]))).dumped()
    assert history_needs_no_fold([], KAI, [])
    assert not history_needs_no_fold(history, KAI, [])

    assert_gone(scrub_history(history, Rules(NIA)))
    assert_gone(without_members_files(history, NIA))


async def test_a_purge_finds_a_name_in_raw_text_but_not_in_base64(web):
    url, served = SERVED["text"]
    history = (await read_from_kai(web, url, served)).dumped()
    assert not history_needs_no_fold(history, NIA, ["secret plan"])

    sent: list = []
    web.files["https://example.com/a.png"] = (noise(64, 64), "image/png")
    wake = Wake()
    wake.runner.agent = build_proactive_agent(
        reading(sent, [{"url": "https://example.com/a.png"}]), system_prompt="s"
    )
    await wake.run()
    stored = wake.dumped()
    encoded = next(
        item["data"]
        for message in stored
        for part in message["parts"]
        if isinstance(part.get("content"), list)
        for item in part["content"]
        if isinstance(item, dict)
    )

    assert history_needs_no_fold(stored, NIA, [encoded[40:52]])


# Skrift's default request body cap, which the history route does not raise.
SAVE_CAP = 11_534_336


def save_bytes(history) -> int:
    """The body ``api.put_history`` sends for this history, in bytes."""
    stored = json.loads(ModelMessagesTypeAdapter.dump_json(history))
    snapshot = build_snapshot(GUILD, stored, revision=1)
    body = {
        "schema_version": snapshot.schema_version,
        "revision": snapshot.revision,
        "checksum": snapshot.checksum,
        "history": snapshot.history,
    }
    return len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode())


def turn(number: int, *contents) -> list:
    """One earlier wake whose tool calls returned ``contents``."""
    calls = [
        ToolCallPart("open_file", {"path": "notes.md"}, f"{number}-{index}")
        for index in range(len(contents))
    ]
    returns = [
        ToolReturnPart("open_file", content, call.tool_call_id)
        for call, content in zip(calls, contents, strict=True)
    ]
    return [
        ModelRequest(parts=[UserPromptPart(f"[WAKE at {number}]")]),
        ModelResponse(parts=calls),
        ModelRequest(parts=returns),
        ModelResponse(parts=[TextPart("done")]),
    ]


def binary(size: int) -> BinaryContent:
    return BinaryContent(data=bytes(size), media_type="image/png")


def worst_wake(file_text: str) -> list:
    """A full picture budget, the full raw text budget, and a file read in
    every other call the wake is allowed."""
    pictures_read = [
        [binary(web_read_sources.RAW_IMAGE_BYTES_PER_WAKE // RAW_IMAGES_PER_WAKE)]
    ] * RAW_IMAGES_PER_WAKE
    text_read = ["a" * RAW_TEXT_LIMIT] * (RAW_TEXT_PER_WAKE // RAW_TEXT_LIMIT)
    used = len(pictures_read) + len(text_read)
    files = [file_text] * (TOOL_CALL_LIMIT - used)
    return turn(2, *pictures_read, *text_read, *files)


def test_the_largest_kept_history_and_a_full_wake_still_save():
    kept = turn(1, [binary((HISTORY_BYTES - 2_000) * 3 // 4)])
    assert not outgrown(kept)
    assert outgrown(turn(1, [binary(HISTORY_BYTES * 3 // 4)]))
    assert outgrown(turn(1, "a" * HISTORY_BYTES))

    # A full budget of pictures and raw text, and about 400 KB of file reads.
    assert save_bytes(kept + worst_wake("line of notes\n" * 340)) < SAVE_CAP
    # Heavy file reads carry the save past the cap: the refused save is folded
    # at the next wake.
    over = kept + worst_wake("line of notes\n" * 1_428)
    assert save_bytes(over) > SAVE_CAP
    assert outgrown(over)
    assert over_save_cap(json.loads(ModelMessagesTypeAdapter.dump_json(over)))


async def test_a_refused_save_makes_the_next_wake_fold_first():
    folded = []

    async def summarize(messages):
        folded.append(messages)
        return "note", {}

    wake = Wake()
    wake.runner.summarize = summarize
    wake.runner.history = turn(1, "old") + turn(2, "new")
    await wake.run()
    assert not folded

    wake.runner.must_compact = True
    await wake.run()
    assert len(folded) == 1
    await wake.run()
    assert len(folded) == 1


async def test_a_picture_too_large_only_before_resizing_opens_raw(web, monkeypatch):
    original = picture(4000, 3000)
    limit = len(original) - 1
    monkeypatch.setattr(web_read_sources, "RAW_IMAGE_BYTES", limit)
    web.files["https://example.com/a.png"] = (original, "image/png")

    wake = await Wake({"url": "https://example.com/a.png", "raw": True}).run()

    (answer,) = wake.returns()
    (shown,) = answer.files
    assert len(shown.data) <= limit


async def test_a_purge_drops_raw_content_of_the_purged_members_file(
    web, redis_client, world
):
    url, served = SERVED["picture"]
    web.files[url] = served
    signed = f"{url}?ex=ffffffff&hm=fresh"
    found = Discord([record(cat(signed, "cat.png"), author=TARGET)])
    wake = await Wake({"url": signed, "raw": True}, discord=found).run()
    history = wake.dumped()
    assert '"binary"' in json.dumps(history)
    await GuildHistoryRepository(redis_client, world).cache(
        build_snapshot(PURGE_GUILD, history, revision=4)
    )
    honest = honest_model([])
    shown: list[str] = []

    def respond(messages, info):
        shown.append(ModelMessagesTypeAdapter.dump_json(list(messages)).decode())
        return honest.function(messages, info)

    replica = Replica(redis_client, world, FunctionModel(respond), name="a")
    await replica.consumer.initialize()
    await submit(redis_client, command())

    assert await replica.consumer.poll_once() == 1

    # The picture cannot be searched: the model rewriting the memory never
    # sees it.
    assert shown
    assert not any('"binary"' in request for request in shown)

    for stored in (
        await stored_v1(redis_client),
        json.dumps(world.durable[PURGE_GUILD].history),
    ):
        assert '"binary"' not in stored
        assert "hm=fresh" not in stored
        assert TARGET not in stored
    assert world.acks[0]["outcome"] == "purged"


async def test_the_runtime_folds_the_wake_after_a_refused_save():
    guild = Guild(discord_records())
    worker = await guild.worker()
    folded = []

    async def summarize(messages):
        folded.append(messages)
        return "note", {}

    worker.runtime.engine.agent_runner.summarize = summarize
    await worker.wake(envelope("one"))
    await worker.wake(envelope("two"))
    assert not folded

    worker.runtime.history_writer._refused_as_too_large.add(GUILD)
    await worker.wake(envelope("three"))

    assert len(folded) == 1
    await worker.stop()


async def picture_wakes(web, side: int, count: int = 12) -> list[int]:
    """``count`` wakes of the real runner, one raw picture each; the numbers of
    the wakes that compacted first."""
    url = "https://example.com/a.png"
    web.files[url] = (noise(side, side), "image/png")
    compacted: list[int] = []
    number = 0

    async def summarize(_messages):
        compacted.append(number)
        return "note", {}

    runner = Wake().runner
    runner.agent = build_proactive_agent(reading([], [{"url": url}]), system_prompt="s")
    runner.summarize = summarize
    for number in range(1, count + 1):  # noqa: B007 — read by summarize
        wake = Wake()
        wake.runner = runner
        await wake.run()
    return compacted


async def test_pictures_wake_after_wake_do_not_compact_every_time(web):
    assert 1_000_000 < len(noise(600, 600)) < 1_100_000

    compacted = await picture_wakes(web, 600)

    assert compacted
    gaps = [
        later - earlier
        for earlier, later in zip(compacted, compacted[1:], strict=False)
    ]
    assert all(gap >= 3 for gap in [compacted[0] - 1, *gaps])


async def summarized_tail(history, **kwargs) -> list:
    async def summarize(_messages):
        return "note"

    compacted = await compact_agent_history(
        history, token_limit=10**9, summarize=summarize, **kwargs
    )
    return compacted[2:]


async def test_a_compaction_keeps_a_small_tail():
    half = binary(TAIL_BYTES // 2)
    big = turn(1, [binary(HISTORY_BYTES * 3 // 4)])

    newest = turn(3, [half])
    assert await summarized_tail(big + turn(2, [half]) + newest) == newest
    # A newest wake alone over the limit leaves the note alone.
    assert await summarized_tail(big + turn(2, [binary(TAIL_BYTES)])) == []
    # So does one with too many pictures.
    crowd = turn(2, [binary(8)] * (TAIL_PICTURES + 1))
    assert await summarized_tail(big + crowd) == []
    fits = turn(2, [binary(8)] * TAIL_PICTURES)
    assert await summarized_tail(turn(1, [binary(8)]) + fits, forced=True) == fits


async def test_a_token_compaction_keeps_its_tail_unless_it_is_too_large():
    async def summarize(_messages):
        return "note"

    async def tail(history) -> list:
        compacted = await compact_agent_history(
            history, token_limit=1, summarize=summarize, keep_messages=8
        )
        return compacted[2:]

    small = turn(1, "a") + turn(2, "b") + turn(3, "c")
    assert await tail(small) == small[-8:]
    newest = turn(3, "c")
    assert await tail(turn(1, "a") + turn(2, "b" * TAIL_BYTES) + newest) == newest


# Every way a read of an attachment can end in an error.
LONG = "&pad=" + "a" * 9_000
FAILURES = {
    "too_long": ("notes.txt", (b"a" * (RAW_TEXT_LIMIT + 1), "text/plain"), ""),
    "raw_unsupported": ("song.mp3", (b"ID3 audio", "audio/mpeg"), ""),
    "fetch_failed": ("gone.txt", None, ""),
    "link_too_long": ("notes.txt", (b"text", "text/plain"), LONG),
    "attachment_unavailable": ("notes.txt", (b"text", "text/plain"), ""),
}


@pytest.mark.parametrize("case", FAILURES)
async def test_a_failed_read_leaves_no_signed_link_behind(web, case):
    filename, served, padding = FAILURES[case]
    unsigned = UNSIGNED.replace("cat.png", filename)
    if served:
        web.files[unsigned] = served
    signed = f"{unsigned}?ex=ffffffff&hm=fresh{padding}"
    # No message is found; a rule about anyone refuses the read outright.
    rules = Rules(NIA) if case == "attachment_unavailable" else None
    wake = await Wake(
        {"url": signed, "raw": True}, discord=Discord([], rules), rules=rules
    ).run()

    (answer,) = wake.returns()
    assert answered(answer)["error"] == case
    history = wake.dumped()
    assert "hm=fresh" in json.dumps(history)
    assert not history_needs_no_fold(history, KAI, [])

    for cleaned in (
        scrub_history(history, Rules(NIA)),
        without_members_files(history, KAI),
    ):
        assert BLOCKED_LINE in json.dumps(cleaned)
        assert "hm=fresh" not in json.dumps(cleaned)
        assert filename not in json.dumps(cleaned)


async def test_a_long_link_is_covered_even_when_the_message_is_found(web):
    signed = f"{SIGNED}{LONG}"
    found = Discord([record(cat(SIGNED), author=KAI)])
    history = (await Wake({"url": signed}, discord=found).run()).dumped()

    assert "hm=fresh" not in json.dumps(scrub_history(history, Rules(KAI)))
    assert "hm=fresh" not in json.dumps(without_members_files(history, KAI))


def naming(user_id: str) -> list[dict]:
    return dumped(turn(1, f"<@{user_id}> said a secret plan"))


def refusing_over_the_cap(world, monkeypatch, cap: int = 4_000) -> None:
    """The web API with a small body cap."""
    monkeypatch.setattr(history_module, "SAVE_CAP", cap)
    monkeypatch.setattr(history_module, "_SAVE_ENVELOPE", 0)
    put = world.put_history

    async def put_history(snapshot):
        if over_save_cap(snapshot.history):
            raise ApplicationAPIError(413, "too large")
        await put(snapshot)

    monkeypatch.setattr(world, "put_history", put_history)


async def refused_save(redis_client, world, history) -> Replica:
    """Postgres names the member, and the newer save of ``history``, which
    does not, was refused."""
    world.durable[PURGE_GUILD] = build_snapshot(PURGE_GUILD, naming(TARGET), revision=3)
    replica = Replica(redis_client, world, honest_model([]), name="a", debounce=0)
    await replica.writer.save(
        guild_id=PURGE_GUILD, history=history, previous_revision=3
    )
    await replica.writer.flush(PURGE_GUILD)
    assert TARGET in json.dumps(world.durable[PURGE_GUILD].history)
    return replica


CLEAN_AND_LARGE = dumped(turn(2, "the same line\n" * 600))


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
async def test_a_purge_after_a_refused_save_replaces_the_stored_copy(
    redis_client, world, monkeypatch, restart, legacy
):
    refusing_over_the_cap(world, monkeypatch)
    replica = await refused_save(redis_client, world, CLEAN_AND_LARGE)
    # The fixture seeds a legacy key.
    await redis_client.delete(legacy_history_key(PURGE_GUILD))
    if legacy:
        await redis_client.set(
            legacy_history_key(PURGE_GUILD), json.dumps(naming(TARGET))
        )
    if restart:
        replica = Replica(redis_client, world, honest_model([]), name="b")
    await replica.consumer.initialize()
    await submit(redis_client, command())

    assert await replica.consumer.poll_once() == 1

    (ack,) = world.acks
    assert ack["outcome"] == "purged"
    assert TARGET not in json.dumps(world.durable[PURGE_GUILD].history)
    assert TARGET_NAME not in json.dumps(world.durable[PURGE_GUILD].history)
    assert not over_save_cap(world.durable[PURGE_GUILD].history)
    assert not replica.writer.was_refused_as_too_large(PURGE_GUILD)
    assert not await redis_client.exists(legacy_history_key(PURGE_GUILD))
    assert await pending_count(redis_client) == 0


async def lagging_purge(redis_client, world, history, broken=None) -> None:
    """A purge where Postgres names the member and the newer v1 ``history``
    does not; no legacy key."""
    await redis_client.delete(legacy_history_key(PURGE_GUILD))
    world.durable[PURGE_GUILD] = build_snapshot(PURGE_GUILD, naming(TARGET), revision=3)
    await GuildHistoryRepository(redis_client, world).cache(
        build_snapshot(PURGE_GUILD, history, revision=4)
    )
    replica = Replica(redis_client, world, honest_model([]), name="a")
    if broken == "save":
        world.fail_puts = True
    elif broken == "compaction":

        async def failing(messages, **_kwargs):
            raise RuntimeError("provider down")

        replica.consumer._compact = failing
    await replica.consumer.initialize()
    await submit(redis_client, command())
    await replica.consumer.poll_once()


async def test_a_purge_replaces_a_lagging_copy_without_a_fold(redis_client, world):
    history = dumped(turn(2, "small"))

    await lagging_purge(redis_client, world, history)

    assert [ack["outcome"] for ack in world.acks] == ["purged"]
    assert world.durable[PURGE_GUILD].history == history


@pytest.mark.parametrize(
    ("broken", "large"), [("compaction", True), ("save", True), ("save", False)]
)
async def test_a_purge_that_cannot_replace_the_stored_copy_stays_pending(
    redis_client, world, monkeypatch, broken, large
):
    refusing_over_the_cap(world, monkeypatch)
    history = CLEAN_AND_LARGE if large else dumped(turn(2, "small"))

    await lagging_purge(redis_client, world, history, broken)

    assert [ack["outcome"] for ack in world.acks] == ["failed"]
    assert TARGET in json.dumps(world.durable[PURGE_GUILD].history)
    assert await pending_count(redis_client) == 1
