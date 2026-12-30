"""Guild-only tools, rollout compatibility and wake lifetime."""

import json
from types import SimpleNamespace

import httpx
import pytest
from claude_fakes import ClaudeServer, text_reply, tool_reply
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)

from proactive_agent import models
from proactive_agent.agent import KimiAgentRunner, ToolBudget
from proactive_agent.api import ApplicationAPI
from proactive_agent.credentials import encode_credential
from proactive_agent.files import (
    FILE_TOOLS,
    create_file,
    delete_file,
    edit_file,
    list_files,
    open_file,
    rename_file,
)
from proactive_agent.parity import parity_tool_functions


def context(handler):
    api = ApplicationAPI(
        base_url="https://unit.invalid/api",
        api_key="test",
        transport=httpx.MockTransport(handler),
    )
    return SimpleNamespace(deps=SimpleNamespace(api=api, guild_id="123"))


async def test_files_wire_and_budget(caplog):
    requests = []

    def respond(request):
        assert request.method == "POST"
        assert request.headers["Authorization"] == "Bearer test"
        assert not request.url.query
        assert request.url.path.startswith("/api/proactive-files/v1/guilds/123/")
        operation = request.url.path.split("/")[-1]
        requests.append((operation, json.loads(request.content)))
        if operation == "list":
            return httpx.Response(
                200, json={"entries": [{"name": "private", "directory": True}]}
            )
        if operation == "open":
            return httpx.Response(200, json={"content": "detail\n", "next_line": 11})
        return httpx.Response(200, json={"ok": True})

    ctx = context(respond)
    path = "private/reference"
    try:
        assert json.loads(await list_files(ctx))["entries"][0]["directory"]
        assert await create_file(ctx, path, "detail") == "Done."
        assert json.loads(await open_file(ctx, path, 8, 3))["next_line"] == 11
        assert await edit_file(ctx, path, "detail", "corrected") == "Done."
        assert await rename_file(ctx, "private", "archive") == "Done."
        assert await delete_file(ctx, "archive/reference") == "Done."
        assert requests == [
            ("list", {"directory": None}),
            ("create", {"path": path, "content": "detail"}),
            ("open", {"path": path, "start_line": 8, "limit": 3}),
            (
                "edit",
                {
                    "path": path,
                    "old_text": "detail",
                    "new_text": "corrected",
                    "replace_all": False,
                },
            ),
            ("rename", {"path": "private", "new_path": "archive"}),
            ("delete", {"path": "archive/reference"}),
        ]
        ctx.deps.budget = ToolBudget(limit=0, reserve=0)
        for tool in parity_tool_functions():
            if tool.__name__ in {file_tool.__name__ for file_tool in FILE_TOOLS}:
                await tool(ctx)
        assert len(requests) == 6
        assert "private" not in caplog.text and "detail" not in caplog.text
    finally:
        await ctx.deps.api.close()


@pytest.mark.parametrize(
    "code,body,expected",
    [
        (404, "route missing", "unavailable"),
        (404, "No such file.", "No such file."),
        (
            400,
            "That change can't be saved because the file would be too large. Use another file.",
            "Use another file.",
        ),
        (409, "No match for old_text.", "No match"),
        (
            409,
            "Multiple matches. Specify more text or set replace_all.",
            "Multiple matches",
        ),
        (503, "private/reference", "unavailable"),
        (422, [{"input": "private/reference"}], "Invalid request"),
    ],
)
async def test_refusals_and_old_web(code, body, expected):
    ctx = context(lambda request: httpx.Response(code, json={"detail": body}))
    try:
        result = await edit_file(ctx, "private/reference", "a", "b")
        assert expected in result and "private" not in result
    finally:
        await ctx.deps.api.close()


def sent_blocks(messages: list[dict]) -> list[dict]:
    """A request's messages without the cache markers, which move each turn."""
    return [
        {
            "role": message["role"],
            "content": [
                {key: value for key, value in block.items() if key != "cache_control"}
                for block in message["content"]
            ],
        }
        for message in messages
    ]


async def test_file_calls_results_and_errors_stay_in_history(monkeypatch):
    monkeypatch.setenv("KMSVP8", encode_credential("k"))
    monkeypatch.delenv("LITELLM_ENDPOINT", raising=False)

    def call(call_id: str, name: str, arguments: dict) -> dict:
        reply = tool_reply(name, arguments)
        reply["content"][0]["id"] = call_id
        return reply

    server = ClaudeServer(
        [
            call("a", "create_file", {"path": "plans/jam.md", "content": "Friday\n"}),
            call("b", "open_file", {"path": "plans/jam.md"}),
            call("c", "open_file", {"path": "plans/none.md"}),
            call("d", "open_file", {}),  # no path: sent back as a retry
            text_reply("done"),
            text_reply("still done"),
        ]
    )
    monkeypatch.setattr(
        models, "AnthropicProvider", lambda *, api_key: server.provider(api_key)
    )

    def respond(request):
        payload = json.loads(request.content)
        if request.url.path.endswith("/create"):
            return httpx.Response(200, json={"ok": True})
        if payload["path"] == "plans/none.md":
            return httpx.Response(404, json={"detail": "No such file."})
        return httpx.Response(200, json={"content": "Friday\n", "next_line": None})

    agent = Agent(models.build_model("claude-opus-5-6"), instructions="guild")
    agent.tool(create_file)
    agent.tool(open_file)
    runner = KimiAgentRunner(agent=agent, summarize=None)
    deps = context(respond).deps
    try:
        await runner.wake("first", deps)
        saved = ModelMessagesTypeAdapter.dump_json(runner.history)
        await runner.wake("second", deps)
    finally:
        await deps.api.close()

    parts = [
        part
        for message in ModelMessagesTypeAdapter.validate_json(saved)
        for part in message.parts
    ]
    calls = [part for part in parts if isinstance(part, ToolCallPart)]
    assert [part.args_as_dict() for part in calls] == [
        {"path": "plans/jam.md", "content": "Friday\n"},
        {"path": "plans/jam.md"},
        {"path": "plans/none.md"},
        {},
    ]
    created, opened, missing = [
        part.content for part in parts if isinstance(part, ToolReturnPart)
    ]
    assert created == "Done."
    assert json.loads(opened) == {"content": "Friday\n", "next_line": None}
    assert "No such file." in missing
    (retry,) = [part for part in parts if isinstance(part, RetryPromptPart)]
    assert retry.tool_name == "open_file"
    before, after = server.requests[-2:]
    previous = sent_blocks(before["messages"])
    assert sent_blocks(after["messages"])[: len(previous)] == previous
    assert after["tools"] == before["tools"] and after["system"] == before["system"]
