"""``source_message_ids``: every message a watcher summary was written from.

``message_ids`` stays the relevant subset (at most 100). A summary is
verified only from its full source list (smarter-dev #2, final contract), so
an envelope from an older bot, without the field, reads as an empty list.
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
from pydantic import ValidationError

from proactive_agent.contracts import NotificationEnvelope

SCHEMA_PATH = (
    Path(__file__).parents[1] / "contracts/proactive/v1/notification.schema.json"
)


def envelope(**fields) -> dict:
    return {
        "schema_version": 1,
        "notification_id": "00000000-0000-4000-8000-000000000001",
        "guild_id": "1",
        "channel_id": "2",
        "channel_name": "general",
        "kind": "watcher_summary",
        "created_at": "2026-12-19T12:00:00Z",
        "body": "Watcher summary: x (relevant message ids: 3)",
        "message_ids": ["3"],
        "wakes": True,
        "passive": False,
        "watcher_usage": {},
        "trace_id": "00000000-0000-4000-8000-000000000002",
        **fields,
    }


def test_an_envelope_from_an_older_bot_has_no_sources():
    parsed = NotificationEnvelope.model_validate(envelope())

    assert parsed.source_message_ids == ()


def test_the_sources_are_read():
    parsed = NotificationEnvelope.model_validate(
        envelope(source_message_ids=["3", "4"])
    )

    assert parsed.source_message_ids == ("3", "4")


@pytest.mark.parametrize(
    "sources",
    [["3", "3"], ["not-an-id"], [str(n) for n in range(1, 1002)]],
    ids=["duplicate", "not-a-snowflake", "over-1000"],
)
def test_invalid_sources_are_refused(sources):
    with pytest.raises(ValidationError):
        NotificationEnvelope.model_validate(envelope(source_message_ids=sources))


def test_the_schema_lists_the_sources_right_after_message_ids():
    schema = json.loads(SCHEMA_PATH.read_text())

    names = list(schema["properties"])
    assert names[names.index("message_ids") + 1] == "source_message_ids"
    assert schema["properties"]["source_message_ids"] == {
        "type": "array",
        "items": {"type": "string", "pattern": "^[0-9]{1,20}$"},
        "uniqueItems": True,
        "maxItems": 1000,
    }
    assert "source_message_ids" not in schema["required"]
    parsed = NotificationEnvelope.model_validate(
        envelope(source_message_ids=["3", "4"])
    )
    jsonschema.validate(parsed.model_dump(mode="json"), schema)
    jsonschema.validate(envelope(), schema)
