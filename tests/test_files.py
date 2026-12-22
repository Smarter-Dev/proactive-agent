"""Guild-only tools, rollout compatibility and wake lifetime."""

import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)

from proactive_agent.agent import ToolBudget, without_file_data
from proactive_agent.api import ApplicationAPI
from proactive_agent.files import (
    FILE_TOOL_NAMES,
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
            if tool.__name__ in FILE_TOOL_NAMES:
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


def test_file_calls_results_and_retries_expire_before_history_save():
    call = ToolCallPart("create_file", {"path": "private", "content": "sensitive"}, "a")
    other = ToolCallPart("remember", {"text": "ok"}, "b")
    reply = ToolReturnPart("open_file", "sensitive", tool_call_id="c")
    retry = RetryPromptPart("private", tool_name="create_file", tool_call_id="a")
    history = [ModelResponse(parts=[call, other]), ModelRequest(parts=[reply, retry])]
    saved = without_file_data(history)
    assert "sensitive" not in str(saved) and "private" not in str(saved)
    assert saved[0].parts[1] is other
    assert saved[0].parts[0].tool_call_id == "a"
    assert reply.content == "sensitive" and call.args["path"] == "private"
