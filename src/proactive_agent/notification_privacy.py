"""Queued notifications checked against Discord before the model reads them.

The bot writes each notification from messages it saw; by the time the
worker reads it, a member may allow only messages addressed to the bot
(smarter-dev #2), and the text alone cannot say which messages it came from
or whether they were addressed. So each notification is checked here, with
Discord's own metadata, and becomes a ledgered body (``message_privacy``):

- a mention or a reply to the bot reads when Discord shows the message and
  the current list allows it; it is dropped otherwise;
- a watcher summary (a forum opener sent straight to the agent is one) or a
  mid-run summary reads only when its ``source_message_ids`` hold every
  relevant id and Discord shows every source as allowed. A source a
  selective member edited after the summary was written counts as not
  addressed: the summary saw the text before the edit. Anything else is
  withheld behind one notice;
- a restart recovery is rebuilt from Discord, one transcript line per
  message;
- a reaction reads by its reactor's rules (a reaction is not a message
  addressed to the bot);
- the other kinds hold no member's words and read as written.

While no member has any rule, a notification Discord could not be asked
about reads unverified, and is withheld on the first read under a rule.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import UTC

from proactive_agent.blocked_users import first_snowflake
from proactive_agent.channel_labels import ChannelNameCheck
from proactive_agent.contracts import NotificationEnvelope
from proactive_agent.discord import MESSAGE_UNAVAILABLE_STATUSES, DiscordRESTError
from proactive_agent.environment import ChannelEnvironment
from proactive_agent.message_privacy import LedgeredText, MessageFacts, message_hidden
from proactive_agent.optout_gate import names_blocked_user, scrub_blocked_ids
from proactive_agent.saved_text import ADDRESSED_KINDS
from proactive_agent.types import BlockedMessage, ChannelMessage

logger = logging.getLogger(__name__)

# Discord requests one wake's notifications may spend on checks.
MAX_NOTIFICATION_LOOKUPS = 100
# Discord's page size for a channel read.
CHANNEL_WINDOW = 100
SUMMARY_KINDS = frozenset({"watcher_summary", "new_messages"})
# Kinds whose body is rebuilt one message at a time from Discord, so a
# blocked member's id in the body withholds only that member's messages.
REBUILT_PER_MESSAGE_KINDS = frozenset({"recovery"})
WITHHELD_SUMMARY = (
    "A summary of channel activity was withheld: the messages it was written "
    "from could not all be checked against members' privacy choices."
)
RECOVERY_HEADER = (
    "The bot restarted; these messages arrived while it was down, as Discord "
    "shows them now:"
)
_REACTOR = re.compile(r"\(id ([0-9]{1,20})\) reacted ")


@dataclass(frozen=True)
class CheckedNotification:
    """A notification and the body the model reads, with its ledger, and
    whether its channel's name may be shown (channel_labels); the channel's
    id is shown when it may not."""

    envelope: NotificationEnvelope
    body: LedgeredText
    channel_name_shown: bool = True

    @classmethod
    def unchecked(cls, envelope: NotificationEnvelope) -> CheckedNotification:
        """One nobody checked (tests, evals, an older caller): read
        unverified, so a later read under any rule withholds it."""
        return cls(envelope, LedgeredText.unverified(envelope.body))


class _LookupsExhausted(Exception):
    """This wake's Discord lookups for notifications are spent."""


@dataclass
class _NotificationChecker:
    discord: object
    blocked_users: object
    guild_id: str
    lookups_left: int
    channel_names: ChannelNameCheck

    def __post_init__(self) -> None:
        # Messages already read, by channel then id; None for one Discord
        # no longer has or will not show.
        self._seen: dict[str, dict[str, ChannelMessage | BlockedMessage | None]] = {}

    @property
    def _restricted(self) -> bool:
        return self.blocked_users is not None and self.blocked_users.has_restrictions

    async def check(self, envelope: NotificationEnvelope) -> CheckedNotification | None:
        if envelope.kind not in REBUILT_PER_MESSAGE_KINDS and names_blocked_user(
            envelope.body, self.blocked_users
        ):
            # Backstop for anything queued before a member opted out.
            return None
        if envelope.kind in ADDRESSED_KINDS:
            body = await self._addressed(envelope)
        elif envelope.kind in SUMMARY_KINDS:
            body = await self._summary(envelope)
        elif envelope.kind == "recovery":
            body = await self._recovery(envelope)
        elif envelope.kind == "reaction":
            body = self._reaction(envelope)
        else:
            body = LedgeredText.plain(envelope.body)
        if body is None:
            return None
        return CheckedNotification(
            envelope, body, await self._channel_name_shown(envelope)
        )

    async def _channel_name_shown(self, envelope: NotificationEnvelope) -> bool:
        """A thread's name is its title, its owner's words whoever wrote
        the message; it is shown only while Discord shows it may be."""
        if not self._restricted or envelope.channel_name in ("", envelope.channel_id):
            return True
        return await self.channel_names.name_shown(
            envelope.channel_id, envelope.channel_name
        )

    async def _addressed(self, envelope: NotificationEnvelope) -> LedgeredText | None:
        """The bot's verbatim body, kept when Discord shows the message and
        the list allows it."""
        if len(envelope.message_ids) != 1:
            return self._unverifiable(envelope)
        try:
            message = await self._message(envelope.channel_id, envelope.message_ids[0])
        except (DiscordRESTError, _LookupsExhausted):
            return self._unverifiable(envelope)
        if not isinstance(message, ChannelMessage):
            return None
        facts = message.privacy_facts()
        if message_hidden(self.blocked_users, facts):
            return None
        return LedgeredText.from_parts([(self._scrubbed(envelope.body), (facts,))])

    async def _summary(self, envelope: NotificationEnvelope) -> LedgeredText:
        sources = envelope.source_message_ids
        if not sources or not set(envelope.message_ids) <= set(sources):
            return self._unchecked_summary(envelope)
        try:
            messages = await self._messages(envelope.channel_id, sources)
        except (DiscordRESTError, _LookupsExhausted):
            return self._unchecked_summary(envelope)
        facts: list[MessageFacts] = []
        for message in messages:
            if not isinstance(message, ChannelMessage):
                return self._unchecked_summary(envelope)
            source = self._source_facts(message, envelope)
            if message_hidden(self.blocked_users, source):
                return self._unchecked_summary(envelope)
            facts.append(source)
        return LedgeredText.from_parts([(self._scrubbed(envelope.body), tuple(facts))])

    def _source_facts(
        self, message: ChannelMessage, envelope: NotificationEnvelope
    ) -> MessageFacts:
        """A source's facts as the summary saw it: an edit made after the
        summary was written leaves unknown whether the text it read was
        addressed, so it counts as not addressed."""
        edited_after = (
            message.edited_at is not None
            and message.edited_at > envelope.created_at.astimezone(UTC)
        )
        return MessageFacts(
            message_id=message.id,
            author_id=message.author_id,
            addressed=message.addressed_to_bot and not edited_after,
        )

    async def _recovery(self, envelope: NotificationEnvelope) -> LedgeredText | None:
        """The missed messages as Discord shows them now, one line each;
        dropped when none of them can be shown."""
        try:
            messages = await self._messages(envelope.channel_id, envelope.message_ids)
        except (DiscordRESTError, _LookupsExhausted):
            return self._unverifiable(envelope)
        found = [message for message in messages if message is not None]
        if not any(isinstance(message, ChannelMessage) for message in found):
            return None
        environment = ChannelEnvironment(
            visible=found, bot_user_id=self.discord.bot_user_id or ""
        )
        return LedgeredText.plain(RECOVERY_HEADER) + environment.render_ledgered(found)

    def _reaction(self, envelope: NotificationEnvelope) -> LedgeredText | None:
        """A reaction by its reactor's rules, dated by when it was made."""
        reactor = _REACTOR.search(envelope.body)
        if reactor is None:
            return self._unverifiable(envelope)
        facts = MessageFacts(
            message_id=str(first_snowflake(envelope.created_at)),
            author_id=reactor[1],
            addressed=False,
        )
        if message_hidden(self.blocked_users, facts):
            return None
        return LedgeredText.from_parts([(self._scrubbed(envelope.body), (facts,))])

    def _unverifiable(self, envelope: NotificationEnvelope) -> LedgeredText | None:
        """Dropped under any rule; unverified while there is none."""
        if self._restricted:
            return None
        return LedgeredText.unverified(envelope.body)

    def _unchecked_summary(self, envelope: NotificationEnvelope) -> LedgeredText:
        if self._restricted:
            return LedgeredText.plain(WITHHELD_SUMMARY)
        return LedgeredText.unverified(envelope.body)

    def _scrubbed(self, text: str) -> str:
        return scrub_blocked_ids(text, self.blocked_users)

    async def _message(
        self, channel_id: str, message_id: str
    ) -> ChannelMessage | BlockedMessage | None:
        [message] = await self._messages(channel_id, (message_id,))
        return message

    async def _messages(
        self, channel_id: str, message_ids: tuple[str, ...]
    ) -> list[ChannelMessage | BlockedMessage | None]:
        """Each message as Discord shows it now, in the order asked. Several
        come from one channel read where they fit in it; the rest are asked
        one by one. A message Discord will not show, or no longer has, is
        None. Raises _LookupsExhausted before spending past the budget, and
        any other Discord failure as it is."""
        seen = self._seen.setdefault(channel_id, {})
        missing = [message_id for message_id in message_ids if message_id not in seen]
        if len(missing) > 1:
            await self._read_window(channel_id, missing, seen)
            missing = [message_id for message_id in missing if message_id not in seen]
        if len(missing) > self.lookups_left:
            raise _LookupsExhausted
        for message_id in missing:
            self.lookups_left -= 1
            seen[message_id] = await self._fetch(channel_id, message_id)
        return [seen[message_id] for message_id in message_ids]

    async def _read_window(
        self, channel_id: str, message_ids: list[str], seen: dict
    ) -> None:
        """One channel read ending at the newest asked id. A message hidden
        there has no id, so only the shown ones are recorded; a failed read
        leaves every message to be asked alone."""
        if self.lookups_left < 1:
            raise _LookupsExhausted
        self.lookups_left -= 1
        newest = max(int(message_id) for message_id in message_ids)
        try:
            window = await self.discord.channel_history(
                channel_id,
                guild_id=self.guild_id,
                limit=CHANNEL_WINDOW,
                before_id=str(newest + 1),
            )
        except DiscordRESTError as error:
            logger.warning(
                "notification check channel read failed status=%s", error.status_code
            )
            return
        for message in window:
            if isinstance(message, ChannelMessage) and message.id in message_ids:
                seen[message.id] = message

    async def _fetch(
        self, channel_id: str, message_id: str
    ) -> ChannelMessage | BlockedMessage | None:
        try:
            return await self.discord.fetch_message(
                channel_id, message_id, guild_id=self.guild_id
            )
        except DiscordRESTError as error:
            if error.status_code in MESSAGE_UNAVAILABLE_STATUSES:
                return None
            logger.warning(
                "notification check lookup failed status=%s", error.status_code
            )
            raise


async def check_notifications(
    notifications,
    *,
    discord,
    blocked_users,
    guild_id: str,
    max_lookups: int = MAX_NOTIFICATION_LOOKUPS,
    known_channels: dict[str, dict] | None = None,
) -> list[CheckedNotification]:
    """The notifications the model may read, in order, each with its
    ledgered body; dropped ones are left out. ``known_channels`` are the
    channels already read this wake, by id."""
    channel_names = ChannelNameCheck(
        discord, blocked_users, guild_id, known_channels=known_channels
    )
    checker = _NotificationChecker(
        discord, blocked_users, guild_id, max_lookups, channel_names
    )
    checked = []
    for envelope in notifications:
        result = await checker.check(envelope)
        if result is not None:
            checked.append(result)
    return checked


def render_checked_notifications(notifications, dropped: int = 0) -> LedgeredText:
    """The brief's notification block: one line per notification (its body
    may run on), each carrying its body's ledger."""
    rendered = LedgeredText.plain("NOTIFICATIONS since your last wake (oldest first):")
    if dropped:
        rendered += LedgeredText.plain(f"({dropped} older notifications were dropped)")
    for notification in notifications:
        envelope = notification.envelope
        rendered += LedgeredText(
            text=_notification_prefix(envelope, notification.channel_name_shown)
            + notification.body.text,
            segments=notification.body.segments,
        )
    return rendered


def _notification_prefix(
    envelope: NotificationEnvelope, channel_name_shown: bool = True
) -> str:
    stamp = envelope.created_at.astimezone(UTC).strftime("%H:%M")
    channel_name = envelope.channel_name if channel_name_shown else ""
    channel = channel_name or envelope.channel_id
    if channel_name and envelope.channel_id:
        # The brief lists the channels only now and then (#278); each
        # notification says which id to act on.
        channel = f"{channel}, channel_id={envelope.channel_id}"
    channel_prefix = f"[#{channel}] " if channel else ""
    return f"{channel_prefix}[{stamp} UTC, {envelope.kind}] "
