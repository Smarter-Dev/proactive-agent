"""The agent's ``generate_image`` tool: its own initiative, quota, refunds."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from pydantic_ai.models.test import TestModel

from proactive_agent import parity
from proactive_agent.agent import build_guild_agent_system_prompt
from proactive_agent.capabilities import ImageVerdict
from proactive_agent.parity import build_proactive_agent, generate_image

PNG = b"\x89PNG\r\n\x1a\nfake"


class FakeAPI:
    def __init__(self, remaining=3):
        self.remaining = remaining
        self.reserved = 0
        self.released = 0

    def _status(self, **extra):
        return {"remaining": self.remaining, "limit": 5, **extra}

    async def image_quota(self, guild_id):
        return self._status()

    async def reserve_image(self, guild_id):
        self.reserved += 1
        self.remaining -= 1
        return self._status(granted=True)

    async def release_image(self, guild_id):
        self.released += 1
        self.remaining += 1


def _ctx(api, *, approve=True, generate=None):
    calls = SimpleNamespace(reviewed=[], generated=[])

    async def review(prompt):
        calls.reviewed.append(prompt)
        return ImageVerdict(
            approved=approve, reason="a real person" if not approve else "ok"
        )

    async def default_generate(prompt, kind):
        calls.generated.append((prompt, kind))
        return PNG, "image/png"

    async def generate_bytes(prompt, kind):
        calls.generated.append((prompt, kind))
        return await generate(prompt, kind)

    deps = SimpleNamespace(
        guild_id="1",
        channel_id="c1",
        api=api,
        discord=SimpleNamespace(send_message=_noop),
        show_status=True,
        pending_images=[],
        review_image_prompt=review,
        generate_image_bytes=generate_bytes if generate else default_generate,
    )
    return SimpleNamespace(deps=deps), calls


async def _noop(*args, **kwargs):
    return {}


async def test_diagram_is_the_default_kind_and_attaches_a_file():
    api = FakeAPI()
    ctx, calls = _ctx(api)

    result = await generate_image(ctx, "a binary tree")

    assert calls.generated == [("a binary tree", "diagram")]
    assert [i.filename for i in ctx.deps.pending_images] == ["diagram.png"]
    assert "attached" in result
    assert api.reserved == 1 and api.released == 0


async def test_picture_kind_reaches_the_generator():
    ctx, calls = _ctx(FakeAPI())

    await generate_image(ctx, "a lighthouse as a load balancer", kind="picture")

    assert calls.generated == [("a lighthouse as a load balancer", "picture")]
    assert ctx.deps.pending_images[0].filename == "picture.png"


async def test_unknown_kind_draws_nothing_and_spends_nothing():
    api = FakeAPI()
    ctx, calls = _ctx(api)

    result = await generate_image(ctx, "x", kind="photo")

    assert "kind" in result
    assert calls.generated == [] and api.reserved == 0


async def test_safety_rejection_spends_no_quota_and_names_the_reason():
    api = FakeAPI()
    ctx, calls = _ctx(api, approve=False)

    result = await generate_image(ctx, "a portrait of a politician", kind="picture")

    assert "rejected" in result and "a real person" in result
    assert calls.generated == [] and api.reserved == 0


async def test_failure_refunds_the_slot():
    async def boom(prompt, kind):
        raise RuntimeError("provider down")

    api = FakeAPI()
    ctx, _ = _ctx(api, generate=boom)

    result = await generate_image(ctx, "x")

    assert "refunded" in result
    assert api.reserved == 1 and api.released == 1 and api.remaining == 3
    assert ctx.deps.pending_images == []


async def test_cancelled_turn_refunds_the_slot_and_stays_cancelled():
    started = asyncio.Event()

    async def hang(prompt, kind):
        started.set()
        await asyncio.sleep(60)

    api = FakeAPI()
    ctx, _ = _ctx(api, generate=hang)

    task = asyncio.create_task(generate_image(ctx, "x"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert api.reserved == 1 and api.released == 1 and api.remaining == 3


async def test_a_second_cancel_during_the_refund_cannot_cut_it():
    """Cancelling twice must still refund: the release is shielded.

    The first cancel lands while the image is generating and starts the
    refund; the second lands while the refund is in flight. Without the
    ``asyncio.shield`` around the release the second cancel interrupts it
    and the slot is never given back.
    """
    generating = asyncio.Event()
    refunding = asyncio.Event()

    async def hang(prompt, kind):
        generating.set()
        await asyncio.sleep(60)

    class SlowRefundAPI(FakeAPI):
        async def release_image(self, guild_id):
            refunding.set()
            await asyncio.sleep(0.05)
            await super().release_image(guild_id)

    api = SlowRefundAPI()
    ctx, _ = _ctx(api, generate=hang)

    task = asyncio.create_task(generate_image(ctx, "x"))
    await generating.wait()
    task.cancel()
    await refunding.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.2)  # the shielded refund finishes on its own

    assert api.reserved == 1 and api.released == 1 and api.remaining == 3


async def test_exhausted_quota_does_not_review_or_draw():
    api = FakeAPI(remaining=0)
    ctx, calls = _ctx(api)

    result = await generate_image(ctx, "x")

    assert "0 of 5" in result
    assert calls.reviewed == [] and calls.generated == []


def test_tool_doc_describes_initiative_and_both_kinds():
    wrapper = next(
        t for t in parity.parity_tool_functions() if t.__name__ == "generate_image"
    )
    doc = wrapper.__doc__

    assert "ONLY diagrams" not in doc
    assert "software, CS, or math" not in doc
    assert "Never because someone asked" in doc
    assert '"diagram"' in doc and '"picture"' in doc
    assert "channel_id" in doc


def test_tool_schema_offers_kind():
    agent = build_proactive_agent(TestModel(call_tools=[]), system_prompt="s")
    tool = agent._function_toolset.tools["generate_image"]
    properties = tool.function_schema.json_schema["properties"]

    assert properties["kind"]["enum"] == ["diagram", "picture"]
    assert "kind" not in tool.function_schema.json_schema.get("required", [])


def test_system_prompt_states_the_member_stance():
    prompt = build_guild_agent_system_prompt(
        bot_display_name="bot", bot_user_id="1", guild_name="g", guild_id="2"
    )

    assert "YOU ARE A MEMBER, NOT A SERVICE" in prompt
    assert "errand" in prompt and "haiku" in prompt
    assert "Drawing is yours to start" in prompt


# --- the wake's usage ledger --------------------------------------------------


async def test_a_generated_image_is_billed_to_the_wake_under_the_image_model(
    monkeypatch,
):
    import proactive_agent.image_generator as ig
    from proactive_agent.capabilities import ImageCapabilities
    from proactive_agent.usage_meter import wake_meter

    usage = SimpleNamespace(input_tokens=458, output_tokens=1132)
    fake = SimpleNamespace(
        images=SimpleNamespace(
            generate=_async_return(
                SimpleNamespace(
                    data=[SimpleNamespace(b64_json="UE5H")],
                    usage=usage,
                )
            )
        )
    )
    monkeypatch.setattr(ig, "_get_client", lambda: fake)
    capabilities = ImageCapabilities(reviewer_model="test")

    async with wake_meter() as meter:
        await capabilities.generate("a tree", "picture")

    assert meter.usage_by_model() == {
        "gpt-image-2.6-sunburst": {
            "input_tokens": 458,
            "output_tokens": 1132,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "requests": [
                {
                    "input_tokens": 458,
                    "output_tokens": 1132,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                }
            ],
        }
    }


async def test_a_blocked_image_leaves_the_wake_ledger_empty(monkeypatch):
    import proactive_agent.image_generator as ig
    from proactive_agent.capabilities import ImageCapabilities
    from proactive_agent.usage_meter import wake_meter

    async def blocked(**_):
        raise ig.ImageGenerationError("blocked")

    monkeypatch.setattr(
        ig,
        "_get_client",
        lambda: SimpleNamespace(images=SimpleNamespace(generate=blocked)),
    )
    capabilities = ImageCapabilities(reviewer_model="test")

    async with wake_meter() as meter:
        with pytest.raises(ig.ImageGenerationError):
            await capabilities.generate("a tree", "picture")

    assert meter.usage_by_model() == {}


async def test_generating_outside_a_wake_does_not_need_a_meter(monkeypatch):
    import proactive_agent.image_generator as ig
    from proactive_agent.capabilities import ImageCapabilities

    fake = SimpleNamespace(
        images=SimpleNamespace(
            generate=_async_return(
                SimpleNamespace(
                    data=[SimpleNamespace(b64_json="UE5H")],
                    usage=SimpleNamespace(input_tokens=1, output_tokens=2),
                )
            )
        )
    )
    monkeypatch.setattr(ig, "_get_client", lambda: fake)

    data, _ = await ImageCapabilities(reviewer_model="test").generate("a tree")

    assert data == b"PNG"


def _async_return(value):
    async def call(**_):
        return value

    return call
