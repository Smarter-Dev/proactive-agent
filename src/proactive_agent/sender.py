"""Who the agent posts as: the existing bot, or Qubit (smarter-dev #598).

Everything members see from the agent (replies, files, reactions, status
lines, failure notices) goes through ``DiscordSender``. Reads, and closing a
forum post, stay on ``DiscordREST`` with the existing bot's token.

The switch picks the sender, never the token: once a channel is Qubit's, a
missing or refused token fails the send. It does not fall back to the existing
bot, which would hide the fault and answer under two names.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Collection
from datetime import datetime
from typing import Any

from proactive_agent.discord import DiscordREST, DiscordRESTError

logger = logging.getLogger(__name__)

# Trying again cannot help: the token is bad, or Qubit may not post there.
REFUSED_STATUSES = frozenset({401, 403})


class QubitSendRefused(DiscordRESTError):
    """Qubit cannot make this send, now or on a retry."""


class DiscordSender:
    """Posts as the existing bot, or as Qubit where the switch says so.

    Qubit posts in every channel once ``switched_at`` is set, also while that
    time is still ahead: it dates which old messages count as the bot's, not
    when to start. Before that it posts only in ``test_channel_ids``, which
    are exact ids: a thread is listed by its own id, not its parent's.
    """

    def __init__(
        self,
        reader: Any,
        *,
        qubit: DiscordREST | None = None,
        switched_at: datetime | None = None,
        test_channel_ids: Collection[str] = (),
    ):
        self._reader = reader
        self._qubit = qubit
        self._switched_at = switched_at
        self._test_channel_ids = frozenset(test_channel_ids)
        if qubit is None and (switched_at is not None or self._test_channel_ids):
            logger.error("Qubit is switched on but has no usable token")

    async def close(self) -> None:
        if self._qubit is not None:
            await self._qubit.close()

    def posts_as_qubit(self, channel_id: str) -> bool:
        return self._switched_at is not None or str(channel_id) in (
            self._test_channel_ids
        )

    async def send_message(
        self, channel_id: str, content: str, *, feature: str, **options: Any
    ) -> dict[str, Any]:
        return await self._send(
            channel_id,
            feature,
            lambda client: client.send_message(channel_id, content, **options),
        )

    async def send_files(
        self, channel_id: str, files: list, *, feature: str, **options: Any
    ) -> dict[str, Any]:
        return await self._send(
            channel_id,
            feature,
            lambda client: client.send_files(channel_id, files, **options),
        )

    async def add_reaction(
        self, channel_id: str, message_id: str, emoji: str, *, feature: str
    ) -> None:
        await self._send(
            channel_id,
            feature,
            lambda client: client.add_reaction(channel_id, message_id, emoji),
        )

    async def _send(
        self, channel_id: str, feature: str, call: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        if not self.posts_as_qubit(channel_id):
            return await call(self._reader)
        try:
            if self._qubit is None:
                raise QubitSendRefused(None, "Qubit has no usable token")
            return await call(self._qubit)
        except DiscordRESTError as error:
            # Never the message text: DiscordRESTError carries none.
            logger.error(
                "Qubit send failed feature=%s channel=%s status=%s: %s",
                feature,
                channel_id,
                error.status_code,
                error,
            )
            if error.status_code in REFUSED_STATUSES:
                raise QubitSendRefused(error.status_code, str(error)) from error
            raise


def build_sender(settings: Any, reader: DiscordREST) -> DiscordSender:
    """The worker's sender, from its settings."""
    token = settings.qubit_bot_token
    return DiscordSender(
        reader,
        # A header holds ASCII only; anything else is no token of Discord's
        # and must fail the sends, not the worker's start.
        qubit=DiscordREST(bot_token=token) if token and token.isascii() else None,
        switched_at=settings.qubit_switched_at,
        test_channel_ids=settings.qubit_test_channels,
    )
