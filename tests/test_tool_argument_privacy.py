"""Privacy scrubbing of tool-call arguments and retry text (#650).

Saved history keeps what the agent wrote into its tools, so the opt-out gate
and the purge have to reach it as they reach tool results.
"""

from __future__ import annotations

import json

import pytest
from purge_fakes import TARGET, UserBlockList, dump
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)

from proactive_agent.optout_gate import scrub_history
from proactive_agent.purge import history_needs_no_fold

TAG = f"<{TARGET}:fake_member>"
BLOCKED = UserBlockList(TARGET)


def call(args) -> list[dict]:
    return dump([ModelResponse(parts=[ToolCallPart("any_tool", args, "c1")])])


def scrubbed_args(args):
    return scrub_history(call(args), BLOCKED)[0]["parts"][0]["args"]


def test_object_arguments_stay_an_object_without_the_blocked_user():
    args = {
        "path": f"people/{TAG}.md",
        "new_text": f"ask <@{TARGET}>",
        "nested": [{TARGET: int(TARGET)}],
        "replace_all": False,
    }
    assert scrubbed_args(args) == {
        "path": "people/[blocked user].md",
        "new_text": "ask @[blocked user]",
        "nested": [{"[blocked user]": "[blocked user]"}],
        "replace_all": False,
    }
    assert args["path"] == f"people/{TAG}.md"


def test_string_arguments_are_decoded_and_encoded_only_on_a_match():
    scrubbed = scrubbed_args(json.dumps({"content": f"Zoë\n{TAG}"}))
    assert json.loads(scrubbed) == {"content": "Zoë\n[blocked user]"}
    untouched = '{ "content":"Zo\\u00eb",  "a": 1 }'
    assert scrubbed_args(untouched) == untouched


def test_arguments_that_are_not_json_are_scrubbed_as_text():
    assert scrubbed_args(f'{{"content": "{TAG}') == '{"content": "[blocked user]'
    assert scrubbed_args('{"content": "cut') == '{"content": "cut'


@pytest.mark.parametrize(
    "content",
    [
        f"No file {TAG}.",
        [{"type": "string_type", "loc": ("path",), "msg": "bad", "input": TAG}],
    ],
)
def test_retry_text_loses_the_blocked_user(content):
    history = dump(
        [ModelRequest(parts=[RetryPromptPart(content, tool_name="create_file")])]
    )
    scrubbed = scrub_history(history, BLOCKED)
    assert TARGET not in json.dumps(scrubbed)
    ModelMessagesTypeAdapter.validate_python(scrubbed)


def test_a_history_with_no_match_is_unchanged_and_a_second_scrub_changes_nothing():
    def history(person: str) -> list[dict]:
        return dump(
            [
                ModelResponse(
                    parts=[
                        ToolCallPart("create_file", {"content": f"{person}\n"}, "a"),
                        ToolCallPart("edit_file", f'{{"new_text": "{person}"}}', "b"),
                    ]
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart("create_file", "Done.", tool_call_id="a"),
                        RetryPromptPart(person, tool_name="edit_file"),
                    ]
                ),
            ]
        )

    clean = history("<111:someone_else>\r\n")
    assert scrub_history(clean, BLOCKED) == clean
    once = scrub_history(history(TAG), BLOCKED)
    assert TARGET not in json.dumps(once)
    reloaded = dump(ModelMessagesTypeAdapter.validate_python(once))
    assert scrub_history(reloaded, BLOCKED) == reloaded


@pytest.mark.parametrize(
    "stored",
    [
        ToolCallPart("create_file", json.dumps({"content": "Zoë plays"}), "a"),
        ToolCallPart("create_file", '{"content": "Zo\\u00eb plays', "a"),
        ToolCallPart("create_file", json.dumps({"content": "plays:\nKai"}), "a"),
        ToolCallPart("create_file", json.dumps({"path": 'the "ace".md'}), "a"),
        ToolReturnPart(
            "open_file", json.dumps({"content": "a\nKai"}), tool_call_id="a"
        ),
        ToolReturnPart(
            "open_file",
            json.dumps({"content": json.dumps({"by": "Zoë"})}),
            tool_call_id="a",
        ),
    ],
)
def test_the_purge_sees_names_behind_json_escapes(stored):
    message = (
        ModelResponse(parts=[stored])
        if isinstance(stored, ToolCallPart)
        else ModelRequest(parts=[stored])
    )
    assert not history_needs_no_fold(dump([message]), TARGET, ["Zoë", "Kai", '"ace"'])


@pytest.mark.parametrize(
    "rest",
    ['"\\ud83d"', "9" * 5000, "[" * 200_000 + "]" * 200_000, "[" * 900 + "]" * 900],
    ids=["half an emoji", "huge number", "very deep nesting", "deep nesting"],
)
def test_arguments_python_cannot_round_trip_are_still_scrubbed_and_saved(rest):
    history = scrub_history(call(f'{{"content": "{TAG}", "rest": {rest}}}'), BLOCKED)
    assert TARGET not in history[0]["parts"][0]["args"]
    saved = ModelMessagesTypeAdapter.dump_json(
        ModelMessagesTypeAdapter.validate_python(history)
    )
    reloaded = dump(ModelMessagesTypeAdapter.validate_json(saved))
    assert reloaded == history
    assert scrub_history(reloaded, BLOCKED) == reloaded


@pytest.mark.parametrize("encode", [dict, json.dumps])
def test_text_the_agent_wrote_is_not_taken_for_an_unchecked_notification(encode):
    args = encode({"content": "[#rules] be kind\n[id=3] third rule\nlast"})
    assert scrubbed_args(args) == args


def test_a_hidden_members_line_copied_into_arguments_is_withheld():
    line = f"[id=900000000000000001] A·fake (uid={TARGET}): secret"
    text = scrubbed_args({"content": f"intro\n{line}\nmore secret"})["content"]
    assert text.startswith("intro\n")
    assert "secret" not in text and TARGET not in text


@pytest.mark.parametrize(
    "args",
    [{"user": int(TARGET)}, {TARGET: "x"}, {"by": [{"Zoë": 1}]}],
)
def test_the_purge_sees_numbers_and_keys_in_object_arguments(args):
    assert not history_needs_no_fold(call(args), TARGET, ["Zoë"])
    assert history_needs_no_fold(call({"n": 7, "k": "x"}), TARGET, ["Zoë"])


def test_the_purge_sees_a_numeric_id_in_a_retry_error():
    error = {"type": "string_type", "loc": ("user",), "msg": "b", "input": int(TARGET)}
    history = dump([ModelRequest(parts=[RetryPromptPart([error], tool_name="t")])])
    assert not history_needs_no_fold(history, TARGET, [])
