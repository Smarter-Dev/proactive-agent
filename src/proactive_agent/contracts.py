"""Generated Python representation of the proactive v1 wire contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

NotificationKind = Literal[
    "mention",
    "reply_to_bot",
    "watcher_summary",
    "new_messages",
    "mode_change",
    "instruction_expired",
    "recovery",
    "reaction",
    "channel_enabled",
]


class RequestTokenUsage(BaseModel):
    """One provider request's tokens; cache reads and writes are a subset of
    input."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(0, ge=0)
    output_tokens: int = Field(0, ge=0)
    cache_read_tokens: int = Field(0, ge=0)
    cache_write_tokens: int = Field(0, ge=0)


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(0, ge=0)
    output_tokens: int = Field(0, ge=0)
    cache_read_tokens: int = Field(0, ge=0)
    # Optional, as ``requests``: the totals must match the requests' sums
    # for the ledger to price the requests one by one.
    cache_write_tokens: int = Field(0, ge=0)
    # Each provider request's own counts, which the ledger prices one by one
    # (a long-context tier is decided per request). Optional: bots from
    # before #211 never send it.
    requests: list[RequestTokenUsage] | None = Field(None, max_length=1000)


class NotificationEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    notification_id: UUID
    guild_id: str = Field(pattern=r"^[0-9]{1,20}$")
    channel_id: str = Field(pattern=r"^[0-9]{1,20}$")
    channel_name: str = Field(max_length=100)
    kind: NotificationKind
    created_at: datetime
    body: str
    message_ids: tuple[str, ...]
    # Every message a watcher or mid-run summary was written from
    # (smarter-dev #2); ``message_ids`` is only the relevant subset. Empty
    # from a bot that predates it: such a summary cannot be verified.
    source_message_ids: tuple[
        Annotated[str, StringConstraints(pattern=r"^[0-9]{1,20}$")], ...
    ] = Field((), max_length=1000)
    wakes: bool
    passive: bool
    watcher_usage: dict[str, TokenUsage]
    trace_id: UUID

    @field_validator("source_message_ids")
    @classmethod
    def _sources_are_unique(cls, sources: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(sources)) != len(sources):
            raise ValueError("source_message_ids must not repeat an id")
        return sources


class ControlCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    command_id: UUID
    guild_id: str = Field(pattern=r"^[0-9]{1,20}$")
    channel_id: str = Field(pattern=r"^[0-9]{1,20}$")
    mode: Literal["active", "passive"]
    minutes: int = Field(ge=0, le=1440)
    created_at: datetime
    trace_id: UUID


class HistorySnapshot(BaseModel):
    """The Redis/API representation of one guild's model history."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    guild_id: str = Field(pattern=r"^[0-9]{1,22}$")
    revision: int = Field(ge=0)
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    history: list[dict]


class EnabledChannel(BaseModel):
    channel_id: str
    watch_addendum: str
    # A whole forum switched on (#248); an application that predates the
    # flag leaves it out, and the worker then asks Discord.
    is_forum: bool = False


SNOWFLAKE_PATTERN = r"^[0-9]{15,22}$"
Snowflake = Annotated[str, StringConstraints(pattern=SNOWFLAKE_PATTERN)]
PurgeName = Annotated[str, StringConstraints(min_length=1, max_length=100)]


class PurgeCommand(BaseModel):
    """One per-user privacy purge run, read from the ``privacy:v1:purge`` stream.

    It carries the target's id and names, so it must never be logged.
    Schema copy: contracts/privacy/v1/purge_command.schema.json.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    request_id: UUID
    run_id: UUID
    user_id: Snowflake
    names: list[PurgeName] = Field(max_length=20)
    guild_ids: list[Snowflake] = Field(min_length=1, max_length=500)
    created_at: AwareDatetime

    def __repr__(self) -> str:
        return f"PurgeCommand(run_id={self.run_id}, guilds={len(self.guild_ids)})"

    __str__ = __repr__


class BlockedUsersList(BaseModel):
    """``GET /api/privacy/blocked-users``: users whose messages never reach
    the model. Purges add to it today; the opt-out list takes it over (#74)."""

    revision: int = Field(ge=0)
    user_ids: list[Snowflake]
    # People who opted back in to the AI assistant (smarter-dev #92): their
    # messages written before the time stay hidden. Absent from older servers.
    read_from: dict[Snowflake, AwareDatetime] = Field(default_factory=dict)
    # ``visibility_version=2`` (smarter-dev #2): members whose messages reach
    # the model only when addressed to the bot (a real mention of its id or a
    # direct reply to it). Absent from older servers, which then report those
    # members in ``user_ids`` instead.
    directed_only_user_ids: list[Snowflake] = Field(default_factory=list)
    # Members who switched from addressed-only back to all messages: their
    # ordinary messages written before the time stay hidden.
    all_from: dict[Snowflake, AwareDatetime] = Field(default_factory=dict)


# /api/proactive-wakes/v1: discovery never contains the note.
class DueWake(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: UUID
    guild_id: str = Field(pattern=r"^[0-9]{1,20}$")
    channel_id: str = Field(pattern=r"^[0-9]{1,20}$")


class ScheduledWake(DueWake):
    due_at: AwareDatetime
    note: str = Field(min_length=1, max_length=500)
    attempts: int = Field(ge=0, le=3)
    repeat_every_seconds: int | None = Field(default=None, gt=0)
    first_due_at: AwareDatetime | None = None
    runs_left: int | None = Field(default=None, strict=True, gt=0)
    run_id: UUID | None = None

    @model_validator(mode="after")
    def complete_series(self):
        fields = (self.repeat_every_seconds, self.first_due_at, self.run_id)
        if any(fields) or self.runs_left is not None:
            if not all(fields) or "runs_left" not in self.model_fields_set:
                raise ValueError("Incomplete recurring wake")
        return self
