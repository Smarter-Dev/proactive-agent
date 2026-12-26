"""Pass 2: the Kimi K3 chat agent — tools, budget, persistent history.

The agent keeps its conversation history across wakes (compacted around
100k tokens); the watcher is stateless, so the TTL'd set_watch_instruction
tool is the agent's only way to make sure a relevant follow-up wakes it
again. set_monitoring_mode lets it flip an enabled channel between fast
active ingest and the 15-minute passive sweep.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re
import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from inspect import isawaitable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic_ai import Agent, RunContext, ToolReturn
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModelSettings
from pydantic_ai.usage import UsageLimits

from proactive_agent.environment import (
    ChannelEnvironment,
    InstructionStore,
    WakeActions,
)
from proactive_agent.errors import exception_trace
from proactive_agent.files import FILE_TOOL_NAMES
from proactive_agent.message_privacy import LedgeredText
from proactive_agent.transcript import ISO_STAMP
from proactive_agent.types import ProposedReaction, ProposedResponse
from proactive_agent.usage_meter import UsageMeter, current_meter, metered, request_dict
from proactive_agent.web_fetch import strip_link_signatures

SUMMARIZE_THRESHOLD = 3000


TOOL_CALL_LIMIT = 100
# Calls past the limit that only RESERVED_TOOLS may spend, so a wake that
# used it up can still post, record or report what it has.
TOOL_CALL_RESERVE = 3
RESERVED_TOOLS = (
    "send_channel_message",
    "reply_to_message",
    "create_file",
    "edit_file",
    "schedule_wake",
)
# Pydantic AI stops a run at 50 model requests by default, and a stopped run
# sends nothing. One call per request must fit, with room for free tools,
# refused calls and the final note.
MODEL_REQUEST_LIMIT = TOOL_CALL_LIMIT + TOOL_CALL_RESERVE + 32
MAX_SENDS_PER_WAKE = 2
logger = logging.getLogger(__name__)

# Cache reads and writes are both subsets of input_tokens, as pydantic-ai and
# smarter-dev's llm_pricing count them. Only Claude reports writes.
ZERO_USAGE = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
}


UNKNOWN_TOOL = "unknown_tool"
# What the usage ledger accepts as a tool name (the web's allow-list).
_LEDGER_TOOL_NAME = re.compile(r"[0-9A-Za-z_.-]{1,64}")


def registered_tool_names(agent) -> frozenset[str] | None:
    """The names of the tools *agent* was built with, or None when they
    cannot be read (then only the ledger's own name rule applies)."""
    try:
        names = frozenset(agent._function_toolset.tools)
    except AttributeError:
        return None
    return names or None


def tool_call_counts(messages, known: frozenset[str] | None = None) -> dict[str, int]:
    """How many times each tool was called in *messages*, by tool name.

    Names and counts only: the arguments and results (message text, urls)
    never leave the run. A call the budget refused is still a call the model
    made, so it counts. A name the agent has no tool for (a model can invent
    one, or be talked into one) is counted as ``unknown_tool``, so it can
    neither lose the wake's other details nor put its own text in the ledger.
    """
    counts: dict[str, int] = {}
    for message in messages or ():
        if not isinstance(message, ModelResponse):
            continue
        for part in message.parts:
            if isinstance(part, ToolCallPart):
                name = part.tool_name
                if (known is not None and name not in known) or not (
                    _LEDGER_TOOL_NAME.fullmatch(name)
                ):
                    name = UNKNOWN_TOOL
                counts[name] = counts.get(name, 0) + 1
    return counts


def usage_dict(usage, messages=None) -> dict:
    """Stable token fields from a pydantic-ai RunUsage instance.

    With the run's new *messages*, each of its provider requests' own counts
    too (``requests``): the ledger prices each request on its own, as a
    long-context tier is decided per request.
    """
    tokens = {
        "input_tokens": usage.input_tokens or 0,
        "output_tokens": usage.output_tokens or 0,
        "cache_read_tokens": usage.cache_read_tokens or 0,
        "cache_write_tokens": usage.cache_write_tokens or 0,
    }
    if not (tokens["input_tokens"] or tokens["output_tokens"]) and usage.details:
        # pydantic-ai 1.107 with genai-prices 0.1.5 filled only details for
        # every wake (#102): counts the provider sent never reached billing.
        logger.warning(
            "model usage has details but no token counts: %s", sorted(usage.details)
        )
    requests = [
        request
        for message in messages or ()
        if isinstance(message, ModelResponse)
        and any((request := request_dict(message.usage)).values())
    ]
    if requests:
        tokens["requests"] = requests
    return tokens


def add_usage(total: dict, usage: dict) -> None:
    """Add *usage* to *total*: token counts summed, requests listed."""
    for key, value in usage.items():
        if key == "requests":
            total.setdefault("requests", []).extend(value)
        else:
            total[key] = total.get(key, 0) + value


HISTORY_TOKEN_LIMIT = 100_000
# After compaction, keep roughly this many trailing messages verbatim.
COMPACTION_KEEP_MESSAGES = 8

BUDGET_EXHAUSTED = "Tool budget exhausted — wrap up with your final note now."
RESERVE_ONLY = (
    "Tool limit reached. Calls left: {left}, only for {tools}. Use them now to "
    "post, record or report what you have, then finish with your final note."
)
# Discord caps messages at 2000 chars; dispatch splits anything up to
# SUMMARIZE_THRESHOLD into two messages. Above that the send tools refuse so
# the agent rewrites with its own context still in hand — the in-loop
# equivalent of the chat bot's shorten re-run, at no extra model call.
TOO_LONG_TEMPLATE = (
    "That message is too long to send: {length} characters, and anything over "
    "{limit} can't be delivered. Rewrite it under 1500 characters — keep the "
    "essential answer and any load-bearing code or links — then send again."
)

# Stated in the system prompt so the agent can reason about its own cadence;
# keep in sync with windows.PASSIVE_SECONDS and the plugin's active window.
PASSIVE_SWEEP_MINUTES = 15
ACTIVE_WINDOW_MINUTES = 10
MONITORING_MODES = ("active", "passive")


@dataclass
class ToolBudget:
    limit: int = TOOL_CALL_LIMIT
    reserve: int = TOOL_CALL_RESERVE
    used: int = 0

    def try_spend(self, tool_name: str = "") -> bool:
        """Spend one call. Past the limit, only a RESERVED_TOOLS name can."""
        reserve = self.reserve if tool_name in RESERVED_TOOLS else 0
        if self.used >= self.limit + reserve:
            return False
        self.used += 1
        return True

    def refusal(self) -> str:
        """What a refused tool tells the agent it can still do."""
        left = self.limit + self.reserve - self.used
        if left <= 0:
            return BUDGET_EXHAUSTED
        return RESERVE_ONLY.format(left=left, tools=", ".join(RESERVED_TOOLS))


@dataclass(kw_only=True)
class AgentDeps:
    actions: WakeActions
    skim_transcript: Callable[[str], Awaitable[str]]
    budget: ToolBudget
    enabled_channels: dict[str, str] = field(default_factory=dict)
    channel_envs: (
        Callable[[str], ChannelEnvironment | Awaitable[ChannelEnvironment]]
        | dict[str, ChannelEnvironment]
        | None
    ) = None
    instruction_stores: dict[str, InstructionStore] = field(default_factory=dict)
    # Transitional aliases keep the still-single-channel plugin and replay
    # harness constructible until the guild runtime lands.
    env: ChannelEnvironment | None = None
    instruction_store: InstructionStore | None = None
    # Live runtimes inject a callable(channel_id, mode, minutes) ->
    # confirmation string; None means mode control is unavailable (replay
    # evals).
    request_mode: Callable[[str, str, int], str | Awaitable[str]] | None = None
    # Drains the channel's notification queue mid-run (rendered text, marks
    # the covered messages consumed); None means nothing queues mid-run.
    drain_notifications: (
        Callable[[], str | LedgeredText | Awaitable[str | LedgeredText]] | None
    ) = None
    # Opens one of the guild's recipes by name (#267): the recipe whole, or
    # a refusal for one that is unknown or switched off. None means there
    # are no recipes here (replay evals).
    open_recipe: Callable[[str], Awaitable[str]] | None = None
    # Reads one channel's details by id (#278): its description, a forum's
    # guidelines and tags, and a thread's or post's parent too, or a refusal
    # for a channel out of reach. None means there are none (replay evals).
    channel_details: Callable[[str], Awaitable[str]] | None = None
    # Channels an enabled recipe names by id (#278): the agent may post
    # there and read their details, but never watches them.
    recipe_channels: set[str] = field(default_factory=set)
    # Locks a forum post now and closes it after this wake's messages are
    # sent (#278): (locked, what to tell the agent). None means unavailable.
    close_post: Callable[[str, str], Awaitable[tuple[bool, str]]] | None = None
    # Adds a post of an enabled forum to enabled_channels when the agent
    # names one no notification brought this wake (#278); None adds nothing.
    admit_channel: Callable[[str], Awaitable[object]] | None = None
    # The current channel list for list_channels, with forums and watch
    # instructions (#278); None lists enabled_channels only.
    channel_list: Callable[[], str] | None = None
    # Environments already resolved from a callable provider this wake; in
    # production the provider hits Discord REST, so each channel is fetched
    # at most once no matter how many tools read it.
    resolved_channel_envs: dict[str, ChannelEnvironment] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if (
            self.env is not None or self.instruction_store is not None
        ) and not self.enabled_channels:
            raise ValueError(
                "enabled_channels is required with legacy env or instruction_store"
            )
        if (self.env is not None or self.instruction_store is not None) and len(
            self.enabled_channels
        ) != 1:
            raise ValueError(
                "legacy env or instruction_store requires exactly one enabled channel"
            )
        legacy_channel_id = next(iter(self.enabled_channels), "")
        if self.env is not None and self.channel_envs is None:
            self.channel_envs = {legacy_channel_id: self.env}
        if self.instruction_store is not None and not self.instruction_stores:
            self.instruction_stores = {legacy_channel_id: self.instruction_store}
        if self.env is None and isinstance(self.channel_envs, dict):
            self.env = next(iter(self.channel_envs.values()), None)
        if self.instruction_store is None:
            self.instruction_store = next(iter(self.instruction_stores.values()), None)

    async def channel_env(self, channel_id: str) -> ChannelEnvironment:
        return await fetch_channel_env(
            self.channel_envs, channel_id, self.resolved_channel_envs
        )

    def channel_instruction_store(self, channel_id: str) -> InstructionStore:
        return self.instruction_stores[channel_id]


async def fetch_channel_env(
    channel_envs: (
        Callable[[str], ChannelEnvironment | Awaitable[ChannelEnvironment]]
        | dict[str, ChannelEnvironment]
        | None
    ),
    channel_id: str,
    resolved_channel_envs: dict[str, ChannelEnvironment],
) -> ChannelEnvironment:
    if not callable(channel_envs):
        if channel_envs is None:
            raise KeyError(channel_id)
        return channel_envs[channel_id]
    if channel_id not in resolved_channel_envs:
        fetched = channel_envs(channel_id)
        if isawaitable(fetched):
            fetched = await fetched
        resolved_channel_envs[channel_id] = fetched
    return resolved_channel_envs[channel_id]


# A recipe's channels count while its open_recipe result is in the history;
# after a compaction folds it into the note, opening it again restores them.
RECIPE_CHANNEL_HINT = (
    "If an enabled recipe names this channel, open_recipe it again (free), then retry."
)


async def disabled_channel_error(deps: AgentDeps, channel_id: str) -> str | None:
    if channel_id not in deps.enabled_channels and deps.admit_channel is not None:
        await deps.admit_channel(channel_id)
    if channel_id not in deps.enabled_channels:
        return f"Channel {channel_id} is not enabled for the proactive bot."
    return None


# Condensed operating rules — the full rationale lives in
# scripts/proactive_eval/response-policy.md; keep the two in sync.
_PROMPTS = Path(__file__).parent / "prompts"

OPERATING_POLICY_BRIEF = (_PROMPTS / "operating_policy_brief.md").read_text(
    encoding="utf-8"
)


def _ledgered_return(transcript: LedgeredText) -> ToolReturn:
    """The text for the model, with its ledger kept beside it in history."""
    return ToolReturn(return_value=transcript.text, metadata=transcript.metadata())


def tool_errors_returned(tool_function):
    """Turn a tool crash into feedback the agent can act on.

    An uncaught tool exception would abort the whole wake; the agent can
    usually correct course (wrong id, transient API failure) if it is told
    what went wrong instead.
    """

    @functools.wraps(tool_function)
    async def guarded_tool(ctx, *args, **kwargs):
        try:
            return await tool_function(ctx, *args, **kwargs)
        except Exception as error:  # noqa: BLE001 — surfaced to the agent
            logger.error(
                "proactive tool %s failed\n%s",
                tool_function.__name__,
                exception_trace(error),
            )
            return (
                f"Tool {tool_function.__name__} failed: "
                f"{type(error).__name__}: {error}. Adjust your approach or "
                "try another tool."
            )

    return guarded_tool


def render_channel_list(enabled_channels: dict[str, str]) -> str:
    if not enabled_channels:
        return "You are not enabled in any channels."
    lines = "\n".join(
        f"- {channel_id} — #{channel_name}"
        for channel_id, channel_name in enabled_channels.items()
    )
    return f"Channels you are enabled in (channel_id — name):\n{lines}"


GUILD_AGENT_SYSTEM_PROMPT = (_PROMPTS / "guild_agent_system_prompt.md").read_text(
    encoding="utf-8"
)


def build_guild_agent_system_prompt(
    *,
    bot_display_name: str,
    bot_user_id: str,
    guild_name: str,
    guild_id: str,
    identity_note: str = "",
) -> str:
    return GUILD_AGENT_SYSTEM_PROMPT.format(
        bot_display_name=bot_display_name,
        bot_user_id=bot_user_id,
        identity_note=identity_note,
        guild_name=guild_name,
        guild_id=guild_id,
        max_sends=MAX_SENDS_PER_WAKE,
        response_policy=OPERATING_POLICY_BRIEF,
    )


def build_kimi_agent(
    model: Model | str,
    *,
    system_prompt: str,
    extra_tools: list = (),
    deps_type: type = AgentDeps,
) -> Agent:
    # ``instructions``, not ``system_prompt``: pydantic-ai adds a system prompt
    # only to an empty history, so every fold (compaction, idle, privacy) that
    # rebuilt the history left later wakes without the guild prompt (#456).
    # Instructions are rebuilt from the agent on every run, whatever the history.
    agent = Agent(
        model,
        deps_type=deps_type,
        output_type=str,
        instructions=system_prompt,
    )

    @agent.tool
    @tool_errors_returned
    async def lookup_message(
        ctx: RunContext[AgentDeps], channel_id: str, message_id: str
    ) -> str | ToolReturn:
        """Fetch one channel message verbatim by its message id."""
        if error := await disabled_channel_error(ctx.deps, channel_id):
            return error
        if not ctx.deps.budget.try_spend():
            return ctx.deps.budget.refusal()
        env = await ctx.deps.channel_env(channel_id)
        message = env.lookup(message_id)
        if message is None:
            return f"No message with id {message_id} is visible."
        return _ledgered_return(env.render_ledgered([message]))

    @agent.tool
    @tool_errors_returned
    async def channel_history(
        ctx: RunContext[AgentDeps],
        channel_id: str,
        limit: int = 20,
        before_message_id: str | None = None,
    ) -> str | ToolReturn:
        """Pull the last `limit` channel messages, optionally before a given
        message id."""
        if error := await disabled_channel_error(ctx.deps, channel_id):
            return error
        if not ctx.deps.budget.try_spend():
            return ctx.deps.budget.refusal()
        env = await ctx.deps.channel_env(channel_id)
        return _ledgered_return(
            env.render_ledgered(env.history(limit, before_id=before_message_id))
        )

    @agent.tool
    @tool_errors_returned
    async def skim_messages(
        ctx: RunContext[AgentDeps],
        channel_id: str,
        around_message_id: str,
        radius: int = 40,
    ) -> str | ToolReturn:
        """Have the fast watcher model skim the messages around an id,
        returning a summary with verbatim snippets and message/user ids."""
        if error := await disabled_channel_error(ctx.deps, channel_id):
            return error
        if not ctx.deps.budget.try_spend():
            return ctx.deps.budget.refusal()
        env = await ctx.deps.channel_env(channel_id)
        messages = env.slice_around(around_message_id, radius=radius)
        if not messages:
            return f"No message with id {around_message_id} is visible."
        # The skim model cannot open files: names, not links.
        transcript = env.render_ledgered(messages, attachment_urls=False)
        summary = await ctx.deps.skim_transcript(transcript.text)
        # The summary cannot be split by message: it stands or falls with
        # every message the skim read.
        sources = tuple(
            facts for segment in transcript.segments for facts in segment.messages
        )
        return _ledgered_return(LedgeredText.from_parts([(summary, sources)]))

    @agent.tool
    @tool_errors_returned
    async def send_channel_message(
        ctx: RunContext[AgentDeps], channel_id: str, content: str
    ) -> str:
        """Send a standalone message to the channel: one you are enabled in,
        or one an enabled recipe you opened names by its id."""
        if channel_id not in ctx.deps.recipe_channels and (
            error := await disabled_channel_error(ctx.deps, channel_id)
        ):
            return f"{error} {RECIPE_CHANNEL_HINT}"
        if not ctx.deps.budget.try_spend("send_channel_message"):
            return ctx.deps.budget.refusal()
        if len(ctx.deps.actions.sent) >= MAX_SENDS_PER_WAKE:
            return f"Send limit of {MAX_SENDS_PER_WAKE} per wake reached."
        if len(content) > SUMMARIZE_THRESHOLD:
            return TOO_LONG_TEMPLATE.format(
                length=len(content), limit=SUMMARIZE_THRESHOLD
            )
        ctx.deps.actions.sent.append(
            ProposedResponse(reply_to_id=None, content=content, channel_id=channel_id)
        )
        return "Message sent."

    @agent.tool
    @tool_errors_returned
    async def reply_to_message(
        ctx: RunContext[AgentDeps],
        channel_id: str,
        message_id: str,
        content: str,
    ) -> str:
        """Reply to a specific channel message by id."""
        if error := await disabled_channel_error(ctx.deps, channel_id):
            return error
        if not ctx.deps.budget.try_spend("reply_to_message"):
            return ctx.deps.budget.refusal()
        if len(ctx.deps.actions.sent) >= MAX_SENDS_PER_WAKE:
            return f"Send limit of {MAX_SENDS_PER_WAKE} per wake reached."
        if (await ctx.deps.channel_env(channel_id)).lookup(message_id) is None:
            return f"No message with id {message_id} is visible."
        if len(content) > SUMMARIZE_THRESHOLD:
            return TOO_LONG_TEMPLATE.format(
                length=len(content), limit=SUMMARIZE_THRESHOLD
            )
        ctx.deps.actions.sent.append(
            ProposedResponse(
                reply_to_id=message_id,
                content=content,
                channel_id=channel_id,
            )
        )
        return "Reply sent."

    @agent.tool
    @tool_errors_returned
    async def react_to_message(
        ctx: RunContext[AgentDeps],
        channel_id: str,
        message_id: str,
        emoji: str,
    ) -> str:
        """Add an emoji reaction to a channel message."""
        if error := await disabled_channel_error(ctx.deps, channel_id):
            return error
        if not ctx.deps.budget.try_spend():
            return ctx.deps.budget.refusal()
        if (await ctx.deps.channel_env(channel_id)).lookup(message_id) is None:
            return f"No message with id {message_id} is visible."
        ctx.deps.actions.reactions.append(
            ProposedReaction(message_id=message_id, emoji=emoji, channel_id=channel_id)
        )
        return "Reaction added."

    @agent.tool
    @tool_errors_returned
    async def set_watch_instruction(
        ctx: RunContext[AgentDeps],
        channel_id: str,
        instruction: str,
        ttl_minutes: int = 60,
    ) -> str:
        """Add a TTL'd wake criterion for the stateless watcher (e.g. "watch
        for tech news questions", 60 minutes). The only way a follow-up gets
        watched for."""
        if error := await disabled_channel_error(ctx.deps, channel_id):
            return error
        if not ctx.deps.budget.try_spend():
            return ctx.deps.budget.refusal()
        try:
            entry = ctx.deps.channel_instruction_store(channel_id).set_instruction(
                instruction, ttl_seconds=max(1, ttl_minutes) * 60
            )
        except ValueError as error:
            return str(error)
        return (
            f"Watch instruction {entry.instruction_id} set, expires "
            f"{entry.expires_at:%H:%M} UTC."
        )

    @agent.tool
    @tool_errors_returned
    async def clear_watch_instruction(
        ctx: RunContext[AgentDeps], channel_id: str, instruction_id: str
    ) -> str:
        """Remove one of your watch instructions by its id (e.g. "w1")."""
        if error := await disabled_channel_error(ctx.deps, channel_id):
            return error
        if not ctx.deps.budget.try_spend():
            return ctx.deps.budget.refusal()
        store = ctx.deps.channel_instruction_store(channel_id)
        if store.clear_instruction(instruction_id):
            return f"Watch instruction {instruction_id} cleared."
        return f"No watch instruction with id {instruction_id}."

    @agent.tool
    @tool_errors_returned
    async def list_watch_instructions(
        ctx: RunContext[AgentDeps], channel_id: str
    ) -> str:
        """List your active watch instructions with their ids and expiries."""
        if error := await disabled_channel_error(ctx.deps, channel_id):
            return error
        if not ctx.deps.budget.try_spend():
            return ctx.deps.budget.refusal()
        entries = ctx.deps.channel_instruction_store(channel_id).entries
        if not entries:
            return "No active watch instructions."
        return "\n".join(
            f"{e.instruction_id}: {e.text} (expires {e.expires_at:%H:%M} UTC)"
            for e in entries
        )

    @agent.tool
    @tool_errors_returned
    async def read_notifications(ctx: RunContext[AgentDeps]) -> str | ToolReturn:
        """Read notifications that queued while you've been working: new
        mentions verbatim, other new messages as grouped summaries. Free —
        never spends your tool budget. Check before you finish a wake."""
        if ctx.deps.drain_notifications is None:
            return "No new notifications."
        result = ctx.deps.drain_notifications()
        notifications = await result if isawaitable(result) else result
        if isinstance(notifications, LedgeredText):
            return _ledgered_return(notifications)
        return notifications

    @agent.tool
    @tool_errors_returned
    async def set_monitoring_mode(
        ctx: RunContext[AgentDeps],
        channel_id: str,
        mode: str,
        minutes: int = 10,
    ) -> str:
        """Switch one enabled channel between active (fast ingest) and
        passive (15-minute batch review) monitoring for the given duration."""
        if error := await disabled_channel_error(ctx.deps, channel_id):
            return error
        if not ctx.deps.budget.try_spend():
            return ctx.deps.budget.refusal()
        if mode not in MONITORING_MODES:
            return f"Unknown mode {mode!r}; use one of {MONITORING_MODES}."
        if ctx.deps.request_mode is None:
            return "Mode control is unavailable in this environment."
        result = ctx.deps.request_mode(channel_id, mode, minutes)
        return await result if isawaitable(result) else result

    @agent.tool
    @tool_errors_returned
    async def open_recipe(ctx: RunContext[AgentDeps], name: str) -> str:
        """Open one of this server's recipes by its name (listed under RECIPES
        in your brief) and read its full instructions. Free — never spends
        your tool budget."""
        if ctx.deps.open_recipe is None:
            return "There are no recipes here."
        return await ctx.deps.open_recipe(name)

    @agent.tool
    @tool_errors_returned
    async def list_channels(ctx: RunContext[AgentDeps]) -> str:
        """List every channel you are enabled in, with its channel_id and your
        watch instructions. Free — never spends your tool budget."""
        if ctx.deps.channel_list is not None:
            return ctx.deps.channel_list()
        return render_channel_list(ctx.deps.enabled_channels)

    @agent.tool
    @tool_errors_returned
    async def channel_details(ctx: RunContext[AgentDeps], channel_id: str) -> str:
        """Read one channel's details by its channel_id: its kind and full
        description, or for a forum its guidelines and tags. A thread or
        forum post comes with its parent channel's details too. Free —
        never spends your tool budget."""
        if ctx.deps.channel_details is None:
            return "Channel details are not available here."
        return await ctx.deps.channel_details(channel_id)

    @agent.tool
    @tool_errors_returned
    async def close_and_lock_post(
        ctx: RunContext[AgentDeps], channel_id: str, reason: str
    ) -> str:
        """Close and lock a forum post you are in, only when it clearly breaks
        its forum's guidelines. First explain why in the post itself, in this
        same wake: your messages are sent before the post closes, and no one
        can reply once it is locked. `reason` is a short note for the
        server's audit log."""
        if error := await disabled_channel_error(ctx.deps, channel_id):
            return error
        if ctx.deps.close_post is None:
            return "Closing posts is not available here."
        if ctx.deps.budget.used >= ctx.deps.budget.limit:
            return ctx.deps.budget.refusal()
        # Only a post actually locked spends the action.
        locked, result = await ctx.deps.close_post(channel_id, reason)
        if locked:
            ctx.deps.budget.try_spend()
        return result

    # Parity tools (web search, code run, …) register here; in replay evals
    # the Discord/API-bound ones are stubbed by the caller.
    for tool_function in extra_tools:
        agent.tool(tool_errors_returned(tool_function))

    return agent


def estimated_history_tokens(history: list[ModelMessage]) -> int:
    if not history:
        return 0
    return len(ModelMessagesTypeAdapter.dump_json(history)) // 4


COMPACTION_PROMPT = (_PROMPTS / "compaction_prompt.md").read_text(encoding="utf-8")


async def self_compaction_summary(
    model: Model | str, messages: list[ModelMessage]
) -> tuple[str, dict]:
    """The agent's own carry-forward memory, written by its own model.

    The transcript being folded rides as message history, so the model
    decides what its future self most needs to keep.
    """
    compaction_agent = Agent(model, output_type=str)
    # This request has no tools, so no thinking block signed with the agent's
    # tool set would match it: none is sent, from any provider, and a turn that
    # held only thinking goes with it. It is also one request whose prefix no
    # later request shares, so a message cache breakpoint would only bill the
    # folded transcript at Claude's 1-hour write rate (twice the input rate).
    meter = UsageMeter()
    try:
        result = await compaction_agent.run(
            COMPACTION_PROMPT,
            message_history=without_thinking(messages),
            model_settings={"anthropic_cache_messages": False},
            model=meter.wrap(model),
        )
    except BaseException:
        # A summary that failed (a thinking-only answer cut off at its output
        # limit, a timeout) was billed for every response it got: they go to
        # the meter of the wake or idle fold it ran in, which reports them.
        owner = current_meter.get()
        if owner is not None:
            owner.merge(meter)
        raise
    return result.output, usage_dict(result.usage, result.new_messages())


# A cold fold writes no cache: tools, instructions and messages all off.
COLD_FOLD_SETTINGS = AnthropicModelSettings(
    anthropic_cache_tool_definitions=False,
    anthropic_cache_instructions=False,
    anthropic_cache_messages=False,
)


async def wake_shaped_summary(
    agent: Agent, messages: list[ModelMessage], *, warm: bool
) -> tuple[str, dict]:
    """The memory note, asked for in the wake's own request shape.

    The idle fold runs shortly before the 1-hour cache of the last wake
    expires. Sent as the agent's own run (its tools, its instructions, its
    stored history with thinking kept, the message breakpoint on), the
    request shares the wake's whole prefix and reads it from that cache
    instead of billing the history as new input; only the compaction prompt
    is new. ``warm=False`` (the cache is gone or about to be) sends the
    request with no cache breakpoints at all, so it writes nothing: a write
    nobody will read would only bill the prefix and the history at the
    1-hour write rate, and ``fold_cost`` prices the cold fold as plain input.

    The tools are offered, never allowed: a tool call is refused before it
    runs (``UsageLimitExceeded``), and the caller falls back to the
    toolless summary.
    """
    model = agent.model
    sent = without_system_prompts(
        drop_other_models_claude_thinking(messages, getattr(model, "model_name", None))
    )
    meter = UsageMeter()
    try:
        result = await agent.run(
            COMPACTION_PROMPT,
            message_history=sent,
            usage_limits=UsageLimits(tool_calls_limit=0),
            model_settings=None if warm else COLD_FOLD_SETTINGS,
            model=meter.wrap(model),
        )
    except BaseException:
        # Billed for every response it got, as in self_compaction_summary.
        owner = current_meter.get()
        if owner is not None:
            owner.merge(meter)
        raise
    return result.output, usage_dict(result.usage, result.new_messages())


def _is_claude_thinking(part: ModelResponsePart) -> bool:
    return isinstance(part, ThinkingPart) and part.provider_name == "anthropic"


def _without_parts(
    messages: list[ModelMessage],
    drops: Callable[[int, ModelResponse, ModelResponsePart], bool],
) -> list[ModelMessage]:
    """``messages`` minus the response parts ``drops`` names; ``messages``
    itself when it names none.

    A response left empty is dropped and the requests either side of it
    merged, so no empty assistant turn is sent and tool calls stay next to
    their results (a thinking-only response holds no tool call).
    """
    kept: list[ModelMessage] = []
    changed = False
    merge_next = False
    for index, message in enumerate(messages):
        if isinstance(message, ModelResponse):
            parts = [part for part in message.parts if not drops(index, message, part)]
            if len(parts) != len(message.parts):
                changed = True
                if not parts:
                    merge_next = bool(kept) and isinstance(kept[-1], ModelRequest)
                    continue
                message = replace(message, parts=parts)
        elif merge_next and isinstance(message, ModelRequest):
            # The later request keeps its instructions and metadata; the
            # earlier one's parts (tool results first) lead.
            message = replace(message, parts=[*kept.pop().parts, *message.parts])
        merge_next = False
        kept.append(message)
    return kept if changed else messages


def strip_claude_thinking(
    messages: list[ModelMessage], *, start: int = 0
) -> list[ModelMessage]:
    """The messages with Claude's thinking blocks removed from ``start`` on.

    Returns ``messages`` itself when there was nothing to remove.

    A Claude thinking block is signed against the model and the exact
    conversation prefix that produced it (system prompt, tools, every earlier
    message, the block before it). Replayed after that prefix changes, it is a
    400 on accounts the API enforces, and the new Claude key's account is one.
    An edit therefore takes every block after it, never one from the middle
    alone. Text and tool calls stay; other providers' thinking is left alone.
    pydantic-ai retries a rejected block once with drop_block.
    """
    return _without_parts(
        messages, lambda index, _, part: index >= start and _is_claude_thinking(part)
    )


def without_thinking(messages: list[ModelMessage]) -> list[ModelMessage]:
    """The messages with no thinking at all, from any provider.

    For a summarizer: it reads the transcript as a new conversation, where no
    block's prefix holds, and the reasoning is not what it summarizes.
    """
    return _without_parts(messages, lambda _, __, part: isinstance(part, ThinkingPart))


def without_system_prompts(messages: list[ModelMessage]) -> list[ModelMessage]:
    """The messages with no stored system prompt part.

    The guild prompt travels as instructions; a history stored before that
    (it opens with the prompt pydantic-ai added to the first run) would send
    it twice. ``messages`` itself is returned when there is none.
    """
    if not any(
        isinstance(part, SystemPromptPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    ):
        return messages
    kept: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            parts = [p for p in message.parts if not isinstance(p, SystemPromptPart)]
            if not parts:
                continue
            message = replace(message, parts=parts)
        kept.append(message)
    return kept


def with_brief_ledger(
    messages: list[ModelMessage], brief: LedgeredText
) -> list[ModelMessage]:
    """The messages with the brief's ledger on the request that carries it
    (a user-prompt part has no metadata of its own)."""
    for position, message in enumerate(messages):
        if not isinstance(message, ModelRequest):
            continue
        for index, part in enumerate(message.parts):
            if isinstance(part, UserPromptPart) and part.content == brief.text:
                ledgered = replace(
                    message,
                    metadata={
                        **(message.metadata or {}),
                        **brief.request_metadata(index),
                    },
                )
                return [*messages[:position], ledgered, *messages[position + 1 :]]
    return messages


def without_file_data(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Keep tool pairs valid but expire paths and file text at the end of the wake."""

    def sanitized(part):
        if getattr(part, "tool_name", None) in FILE_TOOL_NAMES:
            if isinstance(part, ToolCallPart):
                return replace(part, args={})
            if isinstance(part, (ToolReturnPart, RetryPromptPart)):
                return replace(part, content="File data expired. Reopen if needed.")
        return part

    return [
        replace(message, parts=[sanitized(part) for part in message.parts])
        if any(
            getattr(part, "tool_name", None) in FILE_TOOL_NAMES
            for part in message.parts
        )
        else message
        for message in messages
    ]


# A tool return's metadata key: the text its content becomes after the wake.
RAW_READ_KEY = "raw_read"


def without_raw_reads(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Expire what ``web_read`` returned raw: history keeps a short line with
    the link. A picture stored as base64 would swamp the history's size
    estimate, and a member's file is not kept. Claude thinking signed over
    the raw content goes with it."""
    revised = list(messages)
    first_edit = None
    for position, message in enumerate(messages):
        if not isinstance(message, ModelRequest):
            continue
        parts = []
        for part in message.parts:
            if (
                isinstance(part, ToolReturnPart)
                and isinstance(part.metadata, dict)
                and RAW_READ_KEY in part.metadata
            ):
                metadata = dict(part.metadata)
                part = replace(
                    part, content=metadata.pop(RAW_READ_KEY), metadata=metadata or None
                )
                first_edit = position if first_edit is None else first_edit
            parts.append(part)
        revised[position] = replace(message, parts=parts)
    if first_edit is None:
        return messages
    return strip_claude_thinking(revised, start=first_edit)


def _unsigned_value(value):
    """``value`` with attachment signatures stripped from its strings; the
    value itself when it held none."""
    if isinstance(value, str):
        stripped = strip_link_signatures(value)
        return value if stripped == value else stripped
    if isinstance(value, dict):
        items = {key: _unsigned_value(item) for key, item in value.items()}
        changed = any(items[key] is not value[key] for key in value)
        return items if changed else value
    if isinstance(value, (list, tuple)):
        items = [_unsigned_value(item) for item in value]
        changed = any(new is not old for new, old in zip(items, value, strict=True))
        return type(value)(items) if changed else value
    return value


def without_link_signatures(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Attachment links as history keeps them: without the signature that
    opens the file. ``web_read`` refreshes a link through its message. Claude
    thinking signed over the old text goes with it."""
    revised = list(messages)
    first_edit = None
    for position, message in enumerate(messages):
        parts = []
        changed = False
        for part in message.parts:
            field_name = "args" if isinstance(part, ToolCallPart) else "content"
            value = getattr(part, field_name, None)
            if not isinstance(part, ThinkingPart) and value is not None:
                unsigned_value = _unsigned_value(value)
                if unsigned_value is not value:
                    part = replace(part, **{field_name: unsigned_value})
                    changed = True
            parts.append(part)
        if changed:
            revised[position] = replace(message, parts=parts)
            first_edit = position if first_edit is None else first_edit
    if first_edit is None:
        return messages
    return strip_claude_thinking(revised, start=first_edit)


def without_stored_instructions(messages: list[ModelMessage]) -> list[ModelMessage]:
    """The messages with ``instructions`` cleared on every request.

    pydantic-ai copies the agent's instructions onto each request it makes but
    never re-sends a stored one, so kept in history they only add the prompt's
    size to every request: the history looks several times larger to the
    compaction trigger and the purge's scan.
    """
    return [
        replace(message, instructions=None)
        if isinstance(message, ModelRequest) and message.instructions
        else message
        for message in messages
    ]


def drop_other_models_claude_thinking(
    history: list[ModelMessage], model_name: object
) -> list[ModelMessage]:
    """The history as ``model_name`` is sent it: its own Claude thinking only.

    Every Claude block another model wrote goes, wherever it sits (A, then B,
    then A again sends A none of B's), and the model's own blocks stay.
    Computed from the stored history on every request, each model's blocks
    keep the prefix they were signed with: the other models' blocks were
    already absent when they were written. ``history`` itself is returned
    when there is nothing to drop.
    """
    if not isinstance(model_name, str) or not model_name:
        return history
    return _without_parts(
        history,
        lambda _, message, part: (
            _is_claude_thinking(part)
            and not (message.model_name or "").startswith(model_name)
        ),
    )


def starts_wake_turn(message: ModelMessage) -> bool:
    """True when the message opens a new turn instead of continuing one.

    A ModelRequest carrying only ToolReturnParts is the answer to a
    ToolCallPart in the response before it, so the two belong to the same
    turn and must never be separated.
    """
    return isinstance(message, ModelRequest) and any(
        isinstance(part, UserPromptPart) for part in message.parts
    )


def fold_boundary(history: list[ModelMessage], keep_messages: int) -> int | None:
    """Index where the folded half ends and the kept tail begins.

    Only the start of a turn is a legal boundary. Cutting on a tool-return
    request strands its ToolCallPart at the end of the folded half, and
    pydantic-ai refuses to run a new prompt against a history ending on an
    unanswered call. Prefer the first turn start at or after the ideal cut
    so compaction still frees the tokens it was called to free, and fall
    back to the last one before it when the final turn ran longer than
    ``keep_messages``. None means there is nothing safe to fold.
    """
    ideal = max(0, len(history) - keep_messages)
    for index in range(ideal, len(history)):
        if starts_wake_turn(history[index]):
            return index
    for index in range(ideal - 1, 0, -1):
        if starts_wake_turn(history[index]):
            return index
    return None


def memory_note_pair(summary: str) -> list[ModelMessage]:
    """The standard two-message memory note that replaces folded history."""
    return [
        ModelRequest(
            parts=[
                UserPromptPart(
                    "[COMPACTION MEMORY NOTE — you wrote this yourself when "
                    "your earlier transcript was folded. It is NOT a user "
                    "message: attribute its contents only to the users and "
                    "channels it names, never to whoever engages you next]\n"
                    f"{summary}"
                )
            ]
        ),
        ModelResponse(
            parts=[
                TextPart(
                    "Understood — that is my own memory note, not user "
                    "input. Continuing from there."
                )
            ]
        ),
    ]


MEMORY_NOTE_PREFIX = "[COMPACTION MEMORY NOTE"


def leading_note_pair(history: list[ModelMessage]) -> list[ModelMessage] | None:
    """The memory-note pair a compaction put at the head of the history."""
    if len(history) < 2:
        return None
    note, acknowledgement = history[0], history[1]
    if not isinstance(note, ModelRequest) or not isinstance(
        acknowledgement, ModelResponse
    ):
        return None
    if not any(
        isinstance(part, UserPromptPart)
        and isinstance(part.content, str)
        and part.content.startswith(MEMORY_NOTE_PREFIX)
        for part in note.parts
    ):
        return None
    return [note, acknowledgement]


def is_summary_only(history: list[ModelMessage]) -> bool:
    """Nothing verbatim left: the history is one memory-note pair."""
    return len(history) == 2 and leading_note_pair(history) is not None


async def compact_agent_history(
    history: list[ModelMessage],
    *,
    token_limit: int,
    summarize: Callable[[list[ModelMessage]], Awaitable[str]],
    keep_messages: int = COMPACTION_KEEP_MESSAGES,
) -> list[ModelMessage]:
    """Fold old wakes into a summary once the history outgrows the limit.

    Both halves are cut on a turn boundary, so neither the folded half nor
    the kept tail ever splits a tool call from its return.
    """
    if estimated_history_tokens(history) <= token_limit:
        return history
    cut = fold_boundary(history, keep_messages)
    if not cut:
        return history
    old, tail = history[:cut], history[cut:]
    summary = await summarize(old)
    # The kept tail's Claude thinking was signed with the folded turns in its
    # prefix; behind the note it would no longer match.
    return [*memory_note_pair(summary), *strip_claude_thinking(tail)]


PRIVACY_PURGE_PROMPT = (_PROMPTS / "privacy_purge_prompt.md").read_text(
    encoding="utf-8"
)

PRIVACY_ID_RETRY_PROMPT = (_PROMPTS / "privacy_id_retry_prompt.md").read_text(
    encoding="utf-8"
)

PRIVACY_NAME_RETRY_PROMPT = (_PROMPTS / "privacy_name_retry_prompt.md").read_text(
    encoding="utf-8"
)

PRIVACY_MAX_ID_RETRIES = 2
PRIVACY_MAX_NAME_RETRIES = 1


class PrivacyCompactionError(RuntimeError):
    """The model could not write a valid purged note. Content-free message."""


@dataclass(frozen=True)
class PrivacyNote:
    text: str
    # Whole-word name matches left after the retry; allowed, but reported.
    name_hits: int
    attempts: int
    usage: dict


def build_privacy_purge_prompt(user_id: str, names: list[str]) -> str:
    names_clause = (
        "; they have appeared under these names: "
        + ", ".join(f'"{name}"' for name in names)
        if names
        else ""
    )
    return PRIVACY_PURGE_PROMPT.format(
        user_id=user_id,
        names_clause=names_clause,
        compaction_rules=COMPACTION_PROMPT,
    )


# -- Name matcher (shared spec privacy:v1, identical in the bot and web) ----
#
# Text and names are NFC-normalised and casefolded; names are stripped and
# empty ones dropped. A name made only of ASCII [a-z0-9_] and spaces matches
# where it is neither preceded nor followed by an ASCII letter (so alice2,
# alice_dev and 2alice hit, malice and alicea do not), and is not matched at
# all below 2 characters ("unchecked"). Any other name (CJK, emoji, accents,
# punctuation) matches as a plain substring, at any length.

MIN_CHECKED_ASCII_NAME_CHARS = 2
_ASCII_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_ ")
_ASCII_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz")


def normalise_for_match(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _normalised_names(names: list[str]) -> list[tuple[str, str]]:
    """(original, normalised) pairs, stripped, empty and duplicates dropped."""
    seen: dict[str, str] = {}
    for name in names:
        needle = normalise_for_match(name.strip())
        if needle and needle not in seen:
            seen[needle] = name.strip()
    return [(original, needle) for needle, original in seen.items()]


def _is_ascii_name(needle: str) -> bool:
    return all(character in _ASCII_NAME_CHARS for character in needle)


def checked_names(names: list[str]) -> list[str]:
    """Names the matcher checks (every name but ASCII ones under 2 chars)."""
    return [
        original
        for original, needle in _normalised_names(names)
        if not _is_ascii_name(needle) or len(needle) >= MIN_CHECKED_ASCII_NAME_CHARS
    ]


def unchecked_name_list(names: list[str]) -> list[str]:
    """The names (as given, stripped) too short to match: ASCII under 2 chars."""
    return [
        original
        for original, needle in _normalised_names(names)
        if _is_ascii_name(needle) and len(needle) < MIN_CHECKED_ASCII_NAME_CHARS
    ]


def unchecked_names(names: list[str]) -> int:
    """How many names are too short to match (reported, never matched)."""
    return len(unchecked_name_list(names))


def _name_occurs(haystack: str, needle: str) -> bool:
    if not _is_ascii_name(needle):
        return needle in haystack
    if len(needle) < MIN_CHECKED_ASCII_NAME_CHARS:
        return False
    start = 0
    while (index := haystack.find(needle, start)) != -1:
        end = index + len(needle)
        before = index == 0 or haystack[index - 1] not in _ASCII_LETTERS
        after = end == len(haystack) or haystack[end] not in _ASCII_LETTERS
        if before and after:
            return True
        start = index + 1
    return False


def name_hits(text: str, names: list[str]) -> list[str]:
    """The names (as given) that occur in ``text`` under the privacy:v1 matcher."""
    haystack = normalise_for_match(text)
    return [
        original
        for original, needle in _normalised_names(names)
        if _name_occurs(haystack, needle)
    ]


def mentions_target(text: str, user_id: str, names: list[str]) -> bool:
    """The user id anywhere, or a name under the privacy:v1 matcher."""
    return user_id in text or bool(name_hits(text, names))


# -- Rewrite checks (privacy:v1, identical in the bot) ------------------------
#
# The agent rewrites its memory without the user and its answer is stored.
# The only checks: (1) a non-empty input must come back non-empty, else the
# step fails; (2) the output must not hold the user id, else it is asked
# again, then the step fails; (3) a listed name left after one re-ask is
# stored and reported as a name hit; (4) a model timeout or error fails the
# step. A failing step leaves every stored byte untouched.

PRIVACY_MODEL_TIMEOUT_SECONDS = 120

# The prefix render_transcript_line writes for a member's message:
# `[id=<msg>] [BOT] <TAG>·<display> (uid=<author>)( (reply to id=<msg>))?: `
# The embedded bot wrote the same prefix led by an ISO stamp,
# `[2026-12-18T10:01:00Z] `, so a history it saved reads the same way.
# The display may not contain ": ", so a pre-uid line whose text happens to
# hold " (uid=N): " never matches.
MEMBER_LINE_PREFIX = re.compile(
    rf"^(?:\[{ISO_STAMP}\] )?\[id=(?P<message_id>[0-9]+)\] (?P<bot>\[BOT\] )?"
    r"[A-Z]+·(?P<display>(?:(?!: )[^\n])*?) \(uid=(?P<author_id>[0-9]{1,22})\)"
    r"(?: \(reply to id=[0-9]+\))?: "
)


def string_leaves(value) -> list[str]:
    """Every string inside a JSON-like value, decoded (never re-escaped)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in string_leaves(item)]
    if isinstance(value, list | tuple):
        return [leaf for item in value for leaf in string_leaves(item)]
    return []


async def _run_with_timeout(agent: Agent, prompt: str, history):
    # Billed to the purge's meter (see purge.py), a failed step's requests too.
    try:
        return await asyncio.wait_for(
            agent.run(
                prompt, message_history=history or None, model=metered(agent.model)
            ),
            timeout=PRIVACY_MODEL_TIMEOUT_SECONDS,
        )
    except TimeoutError as error:
        raise PrivacyCompactionError("timeout") from error


async def privacy_compaction_summary(
    model: Model | str,
    messages: list[ModelMessage],
    *,
    user_id: str,
    names: list[str],
    max_id_retries: int = PRIVACY_MAX_ID_RETRIES,
    max_name_retries: int = PRIVACY_MAX_NAME_RETRIES,
) -> PrivacyNote:
    """The agent's own memory note, rewritten by its own model without one user.

    Rewrite checks privacy:v1. An empty note (the input is never empty here)
    fails the step at once ("empty_output"). A note holding the user id is
    asked for again up to ``max_id_retries`` times, then fails
    ("target_id"). A name match is asked about ``max_name_retries`` time(s),
    then the note is stored and the hits reported. A model call over
    PRIVACY_MODEL_TIMEOUT_SECONDS fails ("timeout"); other model errors
    propagate. On any failure the caller leaves the stored history untouched.
    """
    compaction_agent = Agent(model, output_type=str)
    prompt = build_privacy_purge_prompt(user_id, names)
    # No tools here either; see self_compaction_summary.
    history: list[ModelMessage] = without_thinking(messages)
    usage = dict(ZERO_USAGE)
    id_retries = name_retries = attempts = 0
    while True:
        attempts += 1
        result = await _run_with_timeout(compaction_agent, prompt, history)
        add_usage(usage, usage_dict(result.usage, result.new_messages()))
        note = str(result.output)
        if not note.strip():
            raise PrivacyCompactionError("empty_output")
        if user_id in note:
            if id_retries >= max_id_retries:
                raise PrivacyCompactionError("target_id")
            id_retries += 1
            history = result.all_messages()
            prompt = PRIVACY_ID_RETRY_PROMPT.format(user_id=user_id)
            continue
        hits = name_hits(note, names)
        if hits and name_retries < max_name_retries:
            name_retries += 1
            history = result.all_messages()
            prompt = PRIVACY_NAME_RETRY_PROMPT
            continue
        return PrivacyNote(
            text=note, name_hits=len(hits), attempts=attempts, usage=usage
        )


async def purge_agent_history(
    history: list[ModelMessage],
    *,
    summarize: Callable[[list[ModelMessage]], Awaitable[str]],
) -> list[ModelMessage]:
    """Fold the WHOLE history, no kept tail, into the memory-note pair.

    Unlike compact_agent_history nothing is kept verbatim: every raw message
    may hold the purged user's words, so all of it goes through the model.
    An empty history has nothing to fold and is returned as is.
    """
    if not history:
        return history
    return memory_note_pair(await summarize(list(history)))


PRIVACY_WATCH_PROMPT = (_PROMPTS / "privacy_watch_prompt.md").read_text(
    encoding="utf-8"
)

PRIVACY_WATCH_RETRY_PROMPT = (_PROMPTS / "privacy_watch_retry_prompt.md").read_text(
    encoding="utf-8"
)


class WatchDecision(BaseModel):
    instruction_id: str
    action: Literal["keep", "rewrite", "drop"]
    text: str | None = None


class WatchDecisions(BaseModel):
    decisions: list[WatchDecision]


async def privacy_watch_decisions(
    model: Model | str,
    entries: dict[str, str],
    *,
    user_id: str,
    names: list[str],
) -> tuple[dict[str, str | None], int]:
    """The agent decides keep/rewrite/drop for each watch instruction.

    Returns the new text per instruction id (None = drop) and the number of
    kept entries still matching a name. An entry without a decision is kept.
    Rewrite checks privacy:v1: a rewrite with no text fails ("empty_output");
    kept or rewritten text holding the user id is asked again up to
    PRIVACY_MAX_ID_RETRIES times, then fails ("target_id"); a name match is
    asked about once, then accepted and reported; a timeout fails.
    """
    if not entries:
        return {}, 0
    names_clause = (
        "; they have appeared under these names: "
        + ", ".join(f'"{name}"' for name in names)
        if names
        else ""
    )
    prompt = PRIVACY_WATCH_PROMPT.format(
        user_id=user_id,
        names_clause=names_clause,
        entries="\n".join(f"- {key}: {text}" for key, text in entries.items()),
    )
    decision_agent = Agent(model, output_type=WatchDecisions)
    history: list[ModelMessage] | None = None
    id_retries = name_retries = 0
    while True:
        result = await _run_with_timeout(decision_agent, prompt, history)
        by_id = {item.instruction_id: item for item in result.output.decisions}
        outcome: dict[str, str | None] = {}
        for key, text in entries.items():
            decision = by_id.get(key)
            if decision is None or decision.action == "keep":
                outcome[key] = text
            elif decision.action == "drop":
                outcome[key] = None
            elif not (decision.text or "").strip():
                raise PrivacyCompactionError("empty_output")
            else:
                outcome[key] = decision.text.strip()
        kept = [text for text in outcome.values() if text is not None]
        leaks_name = sum(1 for text in kept if name_hits(text, names))
        if any(user_id in text for text in kept):
            if id_retries >= PRIVACY_MAX_ID_RETRIES:
                raise PrivacyCompactionError("target_id")
            id_retries += 1
        elif leaks_name and name_retries < PRIVACY_MAX_NAME_RETRIES:
            name_retries += 1
        else:
            return outcome, leaks_name
        history = result.all_messages()
        prompt = PRIVACY_WATCH_RETRY_PROMPT.format(user_id=user_id)


@dataclass
class KimiAgentRunner:
    """Runs the agent, carrying history across wakes with compaction."""

    agent: Agent
    # Returns the memory note and the tokens writing it spent, which the
    # wake bills under the agent model alongside its own turn.
    summarize: Callable[[list[ModelMessage]], Awaitable[tuple[str, dict]]]
    token_limit: int = HISTORY_TOKEN_LIMIT
    history: list[ModelMessage] = field(default_factory=list)
    # Stores a freshly compacted history (note + kept tail) before the wake's
    # own turn runs, flagged so the idle sweep can drop the tail without a
    # model call if the wake never writes anything newer.
    on_compacted: Callable[[list[ModelMessage]], Awaitable[None]] | None = None
    # A wake that raises after the provider answered was billed all the same:
    # what it spent (its compaction's too) waits here, by model, for the
    # runtime to report and clear.
    model_id: str | None = None
    unreported_usage: dict[str, dict] = field(default_factory=dict)
    # The tools the last wake's turn called, by name (#528). Empty until a
    # turn completes; a wake that raises leaves it empty.
    last_tool_calls: dict[str, int] = field(default_factory=dict)

    async def wake(
        self,
        brief: str | LedgeredText | Callable[[list[ModelMessage]], str | LedgeredText],
        deps: AgentDeps,
    ) -> tuple[str, dict]:
        """One wake. ``brief`` may be a function of the history it is sent
        with, after any compaction: the head of the brief goes whole only to
        a history that no longer holds it (#278). A ledgered brief's ledger
        is stored on the request that carries it."""
        usage = dict(ZERO_USAGE)
        self.last_tool_calls = {}
        model = getattr(self.agent, "model", None)
        model_id = self.model_id or getattr(model, "model_name", "unknown")
        try:
            return await self._wake(brief, deps, usage, model)
        except BaseException:
            if any(value for key, value in usage.items() if key != "requests"):
                add_usage(
                    self.unreported_usage.setdefault(model_id, dict(ZERO_USAGE)), usage
                )
            raise

    async def _wake(
        self,
        brief: str | LedgeredText | Callable[[list[ModelMessage]], str | LedgeredText],
        deps: AgentDeps,
        usage: dict,
        model,
    ) -> tuple[str, dict]:

        async def summarize(messages: list[ModelMessage]) -> str:
            summary, spent = await self.summarize(messages)
            add_usage(usage, spent)
            return summary

        compacted = await compact_agent_history(
            self.history, token_limit=self.token_limit, summarize=summarize
        )
        if compacted is not self.history:
            self.history = compacted
            if self.on_compacted is not None:
                await self.on_compacted(compacted)
        if callable(brief):
            brief = brief(self.history)
        ledgered_brief = brief if isinstance(brief, LedgeredText) else None
        if ledgered_brief is not None:
            brief = ledgered_brief.text
        # The model is sent its own Claude thinking only; the stored history
        # keeps every block, so a model the agent moves back to finds its own.
        sent = without_system_prompts(
            drop_other_models_claude_thinking(
                self.history, getattr(model, "model_name", None)
            )
        )
        meter = UsageMeter()
        # Wrapped only when it is a model: test doubles stand in for agents.
        metered_run = {"model": meter.wrap(model)} if isinstance(model, Model) else {}
        try:
            result = await self.agent.run(
                brief,
                deps=deps,
                message_history=sent or None,
                usage_limits=UsageLimits(request_limit=MODEL_REQUEST_LIMIT),
                **metered_run,
            )
        except BaseException:
            for spent in meter.usage_by_model().values():
                add_usage(usage, spent)
            raise
        new_messages = result.new_messages()
        if ledgered_brief is not None:
            # First: it finds the brief by its exact text, which the edits
            # below rewrite.
            new_messages = with_brief_ledger(new_messages, ledgered_brief)
        new_messages = without_link_signatures(
            without_raw_reads(
                without_file_data(without_stored_instructions(new_messages))
            )
        )
        self.history = [*self.history, *new_messages]
        add_usage(usage, usage_dict(result.usage, result.new_messages()))
        self.last_tool_calls = tool_call_counts(
            result.new_messages(), registered_tool_names(self.agent)
        )
        return result.output, usage
