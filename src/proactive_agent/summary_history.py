"""The saved history as a summary outside a wake (the idle fold, the dream)
sends and stores it: checked against the member list as a wake checks it.

Anything decided differently from the last wake changes the text, which misses
that wake's prompt cache and voids the thinking signed after the change.
"""

from __future__ import annotations

from pydantic_ai.messages import ModelMessage

from proactive_agent.agent import revised_history
from proactive_agent.channel_labels import withhold_unshown_channel_names
from proactive_agent.cleared_names import ClearedNames
from proactive_agent.optout_gate import scrub_history


async def summary_history(
    history: list[dict], *, discord, redis, blocked_users, guild_id: str
) -> tuple[list[ModelMessage], bool]:
    """The messages, and whether privacy changed them since they were stored."""
    withheld = await withhold_unshown_channel_names(
        history,
        discord,
        blocked_users,
        guild_id=guild_id,
        cleared=ClearedNames(redis, guild_id, blocked_users),
    )
    return revised_history(history, scrub_history(withheld, blocked_users))
