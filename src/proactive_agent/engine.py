"""Agent-only half of the former two-pass in-process adapter."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.models import Model

from proactive_agent.agent import (
    ZERO_USAGE,
    AgentDeps,
    KimiAgentRunner,
    ToolBudget,
    add_usage,
    usage_dict,
)
from proactive_agent.brief import whole_head_sent
from proactive_agent.environment import (
    ChannelEnvironment,
    InstructionStore,
    WakeActions,
)
from proactive_agent.message_privacy import LedgeredText
from proactive_agent.notification_privacy import (
    CheckedNotification,
    render_checked_notifications,
)
from proactive_agent.types import ActivationResult
from proactive_agent.usage_meter import UsageMeter, wake_meter

_PROMPTS = Path(__file__).parent / "prompts"

SKIM_SYSTEM_PROMPT = (_PROMPTS / "skim_system_prompt.md").read_text(encoding="utf-8")


def _merge_usage(usage_by_model: dict, model_id: str, usage: dict) -> None:
    add_usage(usage_by_model.setdefault(model_id, dict(ZERO_USAGE)), usage)


@dataclass
class SkimRunner:
    model: Model | str
    _agent: Agent = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._agent = Agent(
            self.model, output_type=str, system_prompt=SKIM_SYSTEM_PROMPT
        )

    async def skim(
        self, transcript: str, meter: UsageMeter | None = None
    ) -> tuple[str, dict]:
        """The skim and its usage. With *meter*, every response the run gets
        lands there too, so a skim that raises still shows what it was billed."""
        metered_run = {} if meter is None else {"model": meter.wrap(self._agent.model)}
        result = await self._agent.run(transcript, **metered_run)
        return result.output, usage_dict(result.usage, result.new_messages())


def render_channel_instructions(
    instruction_stores: dict[str, InstructionStore],
    enabled_channels: dict[str, str],
) -> str:
    sections = ["YOUR WATCH INSTRUCTIONS BY CHANNEL:"]
    for channel_id, channel_name in enabled_channels.items():
        label = channel_name or channel_id
        store = instruction_stores.get(channel_id)
        sections.append(f"WATCH INSTRUCTIONS FOR #{label} (channel_id={channel_id}):")
        if store is None or not store.entries:
            sections.append("- none set")
            continue
        sections.extend(
            f"- {entry.instruction_id} "
            f"(expires {entry.expires_at:%H:%M} UTC): {entry.text}"
            for entry in store.entries
        )
    return "\n".join(sections)


def render_notifications(notifications, dropped: int = 0) -> str:
    return render_checked_notifications(as_checked(notifications), dropped).text


def as_checked(notifications) -> list[CheckedNotification]:
    """Checked notifications as given; an envelope nobody checked reads
    unverified."""
    return [
        notification
        if isinstance(notification, CheckedNotification)
        else CheckedNotification.unchecked(notification)
        for notification in notifications
    ]


WAKE_GUIDANCE = (_PROMPTS / "wake_guidance.md").read_text(encoding="utf-8")


def build_wake_brief(
    notifications,
    dropped: int,
    *,
    instruction_stores: dict[str, InstructionStore],
    enabled_channels: dict[str, str],
    notifications_only: bool = False,
) -> str:
    return build_ledgered_wake_brief(
        notifications,
        dropped,
        instruction_stores=instruction_stores,
        enabled_channels=enabled_channels,
        notifications_only=notifications_only,
    ).text


def build_ledgered_wake_brief(
    notifications,
    dropped: int,
    *,
    instruction_stores: dict[str, InstructionStore],
    enabled_channels: dict[str, str],
    notifications_only: bool = False,
) -> LedgeredText:
    """The brief's notifications, then, unless ``notifications_only``, the
    watch instructions and the closing guidance; the guild runtime has the
    guidance in its system prompt and sends the instructions as they
    change (#278). The ledger describes the notifications' members'
    messages; the rest is the agent's own text."""
    rendered = render_checked_notifications(as_checked(notifications), dropped)
    if notifications_only:
        return rendered
    return joined_blocks(
        rendered,
        LedgeredText.plain(
            render_channel_instructions(instruction_stores, enabled_channels)
        ),
        LedgeredText.plain(WAKE_GUIDANCE),
    )


def joined_blocks(*blocks: LedgeredText) -> LedgeredText:
    """The non-empty blocks with one blank line between each."""
    kept = [block for block in blocks if block.text]
    if not kept:
        return LedgeredText.plain("")
    joined = kept[0]
    for block in kept[1:]:
        joined = joined + LedgeredText.plain("") + block
    return joined


@dataclass
class AgentEngine:
    agent_runner: KimiAgentRunner
    skim: SkimRunner
    agent_model_id: str
    skim_model_id: str
    deps_factory: Callable
    last_deps: AgentDeps | None = field(default=None, init=False, repr=False)

    async def wake(
        self,
        *,
        notifications,
        dropped: int,
        enabled_channels: dict[str, str],
        instruction_stores: dict[str, InstructionStore],
        channel_envs: object | dict[str, ChannelEnvironment],
        brief_preamble: str = "",
        full_brief_preamble: str | None = None,
        scheduled_brief: str = "",
    ) -> ActivationResult:
        """``full_brief_preamble``, when given, is the whole head of the
        brief (channels, recipes, memory) and ``brief_preamble`` only its
        changes; the runner sends the whole head to a history that no longer
        holds one (#278). Without it the brief lists every channel's watch
        instructions and the closing guidance each wake."""
        usage_by_model: dict[str, dict] = {}
        actions = WakeActions()

        async def skim_transcript(transcript: str) -> str:
            meter = UsageMeter()
            try:
                text, usage = await self.skim.skim(transcript, meter=meter)
            except BaseException:
                # A skim that failed (its tool hands the error back to the
                # agent and the wake goes on) was billed for what it got.
                for spent in meter.usage_by_model().values():
                    _merge_usage(usage_by_model, self.skim_model_id, spent)
                raise
            _merge_usage(usage_by_model, self.skim_model_id, usage)
            return text

        deps = self.deps_factory(
            enabled_channels=enabled_channels,
            channel_envs=channel_envs,
            actions=actions,
            instruction_stores=instruction_stores,
            skim_transcript=skim_transcript,
            budget=ToolBudget(),
        )
        if not isinstance(deps, AgentDeps):
            raise TypeError("deps_factory must return AgentDeps")
        self.last_deps = deps
        rest = build_ledgered_wake_brief(
            notifications,
            dropped,
            instruction_stores=instruction_stores,
            enabled_channels=enabled_channels,
            notifications_only=full_brief_preamble is not None,
        )
        if scheduled_brief:
            # Keep the reminder after the notifications heading. Everything
            # above it is read back as the guild's channels, recipes or memory.
            rest = joined_blocks(rest, LedgeredText.plain(scheduled_brief))
        brief: LedgeredText | Callable = joined_blocks(
            LedgeredText.plain(brief_preamble), rest
        )
        if full_brief_preamble is not None:
            short = brief
            full = joined_blocks(LedgeredText.plain(full_brief_preamble), rest)

            def brief_for(history) -> LedgeredText:
                return short if whole_head_sent(history) else full

            brief = brief_for
        # The capabilities the agent's tools call bill to the wake's meter. A
        # wake that raises leaves their spend and its skims' with the runner,
        # whose own spend is already there, for the runtime to report.
        async with wake_meter() as meter:
            try:
                note, usage = await self.agent_runner.wake(brief, deps)
            except BaseException:
                for model_id, spent in meter.usage_by_model().items():
                    _merge_usage(usage_by_model, model_id, spent)
                unreported = self.agent_runner.unreported_usage
                for model_id, spent in usage_by_model.items():
                    _merge_usage(unreported, model_id, spent)
                raise
        _merge_usage(usage_by_model, self.agent_model_id, usage)
        for model_id, spent in meter.usage_by_model().items():
            _merge_usage(usage_by_model, model_id, spent)
        totals = {
            key: sum(entry.get(key, 0) for entry in usage_by_model.values())
            for key in ZERO_USAGE
        }
        return ActivationResult(
            responses=list(actions.sent),
            input_tokens=totals["input_tokens"],
            output_tokens=totals["output_tokens"],
            cache_read_tokens=totals["cache_read_tokens"],
            cache_write_tokens=totals["cache_write_tokens"],
            model_id=self.agent_model_id,
            reactions=tuple(actions.reactions),
            usage_by_model=usage_by_model,
            details={
                "agent": {
                    "tool_calls": deps.budget.used,
                    "note": str(note)[:300],
                    # Which tools the wake called, for the usage ledger (#528).
                    "tool_calls_by_name": dict(
                        getattr(self.agent_runner, "last_tool_calls", None) or {}
                    ),
                },
                "watch_instruction_updates": sum(
                    store.updates for store in instruction_stores.values()
                ),
            },
        )
