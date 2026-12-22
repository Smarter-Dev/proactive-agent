"""REST-only Discord client used by the extracted proactive agent."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime
from typing import Any
from urllib.parse import quote

import httpx

from proactive_agent.bot_identities import BotIdentities
from proactive_agent.message_privacy import (
    REPLY_MESSAGE_TYPE,
    MessageFacts,
    addressed_to_bot,
    message_hidden,
)
from proactive_agent.optout_gate import scrub_blocked_ids
from proactive_agent.types import BlockedMessage, ChannelAttachment, ChannelMessage

DISCORD_API_BASE = "https://discord.com/api/v10"
# Discord's limit on an audit-log reason.
AUDIT_LOG_REASON_MAX = 512
# A message lookup that proves the message is gone or out of reach.
MESSAGE_UNAVAILABLE_STATUSES = frozenset({403, 404})


# Characters that could break out of an ``[attachment: ...]`` marker.
_UNSAFE_FILENAME = re.compile(r"[\x00-\x1f\x7f\u2028\u2029\[\]]")


class DiscordRESTError(Exception):
    def __init__(self, status_code: int | None, message: str):
        super().__init__(message)
        self.status_code = status_code


def _discord_error_code(response: httpx.Response) -> int | None:
    """The numeric ``code`` of a Discord error body, if it has one."""
    try:
        code = response.json().get("code")
    except (AttributeError, ValueError):
        return None
    return code if isinstance(code, int) else None


class DiscordREST:
    def __init__(
        self,
        *,
        bot_token: str,
        timeout: float = 15,
        transport: httpx.AsyncBaseTransport | None = None,
        api_base: str = DISCORD_API_BASE,
        blocked_users=None,
        bot_user_id: str | None = None,
        qubit_user_id: str | None = None,
        qubit_switched_at: datetime | None = None,
    ):
        # Anything with is_blocked(user_id) and hides_message(...); None
        # blocks nobody (tests/evals).
        self._blocked_users = blocked_users
        # The bot's own Discord id, which decides whether a message is
        # addressed to it. Until known (identify()) no message is, so an
        # addressed-only member's messages all stay hidden.
        self.bot_user_id = bot_user_id
        self._qubit_user_id = qubit_user_id
        self._qubit_switched_at = qubit_switched_at
        self._client = httpx.AsyncClient(
            base_url=api_base,
            headers={
                "Authorization": f"Bot {bot_token}",
                "User-Agent": "SmarterDev-ProactiveAgent/1.0",
            },
            timeout=timeout,
            transport=transport,
        )
        self._role_names: dict[str, dict[str, str]] = {}

    @property
    def identities(self) -> BotIdentities:
        """The bot under both its ids (``bot_identities``)."""
        return BotIdentities(
            self.bot_user_id, self._qubit_user_id, self._qubit_switched_at
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def current_user(self) -> dict[str, Any]:
        return (await self._request("GET", "/users/@me")).json()

    async def identify(self) -> dict[str, Any]:
        """The bot's own user, whose id this client keeps from now on."""
        me = await self.current_user()
        self.bot_user_id = str(me["id"])
        return me

    async def guild(self, guild_id: str) -> dict[str, Any]:
        return (await self._request("GET", f"/guilds/{guild_id}")).json()

    async def channel(self, channel_id: str) -> dict[str, Any]:
        return (await self._request("GET", f"/channels/{channel_id}")).json()

    async def guild_channels(self, guild_id: str) -> list[dict[str, Any]]:
        """Every channel of the guild; its threads are not among them."""
        return (await self._request("GET", f"/guilds/{guild_id}/channels")).json()

    async def edit_channel(
        self, channel_id: str, fields: dict[str, Any], *, reason: str | None = None
    ) -> dict[str, Any]:
        """PATCH a channel; ``reason`` goes to the server's audit log."""
        headers = (
            {"X-Audit-Log-Reason": quote(reason[:AUDIT_LOG_REASON_MAX], safe="")}
            if reason
            else {}
        )
        return (
            await self._request(
                "PATCH", f"/channels/{channel_id}", json=fields, headers=headers
            )
        ).json()

    async def fetch_message(
        self, channel_id: str, message_id: str, *, guild_id: str | None = None
    ) -> ChannelMessage | BlockedMessage:
        record = (
            await self._request("GET", f"/channels/{channel_id}/messages/{message_id}")
        ).json()
        role_names = await self._roles(guild_id) if guild_id else {}
        return self._message(
            record, role_names, await self._referenced_author(record, channel_id)
        )

    async def channel_history(
        self,
        channel_id: str,
        *,
        guild_id: str,
        limit: int = 60,
        before_id: str | None = None,
        around_id: str | None = None,
    ) -> list[ChannelMessage | BlockedMessage]:
        remaining = max(1, min(limit, 100))
        params: dict[str, Any] = {"limit": remaining}
        if before_id:
            params["before"] = before_id
        if around_id:
            params["around"] = around_id
        records = (
            await self._request(
                "GET", f"/channels/{channel_id}/messages", params=params
            )
        ).json()
        role_names = await self._roles(guild_id)
        messages = [
            self._message(
                record, role_names, await self._referenced_author(record, channel_id)
            )
            for record in records
        ]
        messages.reverse()
        return messages

    async def send_message(
        self,
        channel_id: str,
        content: str,
        *,
        reply_to_id: str | None = None,
        suppress_embeds: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"content": content}
        if suppress_embeds:
            payload["flags"] = 4
        if reply_to_id:
            payload["message_reference"] = {
                "message_id": reply_to_id,
                "channel_id": channel_id,
            }
            payload["allowed_mentions"] = {"replied_user": False}
        return (
            await self._request(
                "POST", f"/channels/{channel_id}/messages", json=payload
            )
        ).json()

    async def send_files(
        self,
        channel_id: str,
        files: list[tuple[str, bytes, str]],
        *,
        reply_to_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if reply_to_id:
            payload["message_reference"] = {"message_id": reply_to_id}
        multipart = [
            (f"files[{index}]", (filename, data, mime_type))
            for index, (filename, data, mime_type) in enumerate(files)
        ]
        return (
            await self._request(
                "POST",
                f"/channels/{channel_id}/messages",
                data={"payload_json": __import__("json").dumps(payload)},
                files=multipart,
            )
        ).json()

    async def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> None:
        await self._request(
            "PUT",
            f"/channels/{channel_id}/messages/{message_id}/reactions/"
            f"{quote(emoji, safe='')}/@me",
        )

    async def guild_emojis(self, guild_id: str) -> list[dict[str, Any]]:
        return (await self._request("GET", f"/guilds/{guild_id}/emojis")).json()

    async def _roles(self, guild_id: str | None) -> dict[str, str]:
        if not guild_id:
            return {}
        cached = self._role_names.get(guild_id)
        if cached is not None:
            return cached
        records = (await self._request("GET", f"/guilds/{guild_id}/roles")).json()
        cached = {str(record["id"]): record["name"] for record in records}
        self._role_names[guild_id] = cached
        return cached

    async def _referenced_author(
        self, record: dict[str, Any], channel_id: str
    ) -> str | None:
        """Who wrote the message a reply answers; None when unknown.

        Discord embeds the replied-to message; ``null`` means it was deleted
        (unknown). When the preview is left out, the message is fetched: gone
        or out of reach is unknown too, any other failure raises.
        """
        reference = record.get("message_reference") or {}
        if int(record.get("type", 0)) != REPLY_MESSAGE_TYPE or not reference.get(
            "message_id"
        ):
            return None
        if "referenced_message" in record:
            referenced = record["referenced_message"] or {}
            author = referenced.get("author") or {}
            return str(author["id"]) if author.get("id") is not None else None
        parent_channel = str(reference.get("channel_id") or channel_id)
        try:
            response = await self._request(
                "GET",
                f"/channels/{parent_channel}/messages/{reference['message_id']}",
            )
        except DiscordRESTError as error:
            if error.status_code in MESSAGE_UNAVAILABLE_STATUSES:
                return None
            raise
        author = response.json().get("author") or {}
        return str(author["id"]) if author.get("id") is not None else None

    def _hidden(self, record: dict[str, Any], addressed: bool) -> bool:
        author = record.get("author") or {}
        if author.get("id") is None:
            return False
        return message_hidden(
            self._blocked_users,
            MessageFacts(
                message_id=str(record.get("id")),
                author_id=str(author["id"]),
                addressed=addressed,
            ),
        )

    def _blocked(self, user_id, message_id=None) -> bool:
        return self._blocked_users is not None and self._blocked_users.is_blocked(
            str(user_id), message_id
        )

    def _replies_to_hidden(self, record: dict[str, Any]) -> bool:
        """Whether the replied-to message is hidden by its own facts.

        A reply to a hidden message must not carry that message's id into
        the transcript. The parent's own parent is not known here, so it
        counts as addressed only by mentioning the bot.
        """
        referenced = record.get("referenced_message") or {}
        return self._hidden(
            referenced, addressed_to_bot(referenced, self.identities, None)
        )

    def _without_blocked_ids(self, content: str) -> str:
        """Scrub blocked users' ids from the text itself.

        Discord's ``mentions`` list misses mentions inside code blocks and
        anything a bot or webhook wrote, so the content is scanned directly:
        `<@id>`/`<@!id>` become `@[blocked user]`, a bare id `[blocked user]`.
        """
        return scrub_blocked_ids(content, self._blocked_users)

    def _attachment(self, record: dict[str, Any]) -> ChannelAttachment:
        url = str(record.get("url") or "")
        # A file's name is its uploader's text, and the link repeats it.
        filename = self._without_blocked_ids(
            _UNSAFE_FILENAME.sub("_", str(record.get("filename") or "file"))
        )
        if self._without_blocked_ids(url.rsplit("/", 1)[-1]) != url.rsplit("/", 1)[-1]:
            url = ""
        return ChannelAttachment(
            filename=filename,
            url=url,
            content_type=str(record.get("content_type") or "").split(";")[0],
            size=int(record.get("size") or 0),
        )

    def _message(
        self,
        record: dict[str, Any],
        role_names: dict[str, str],
        referenced_author_id: str | None = None,
    ) -> ChannelMessage | BlockedMessage:
        """The common boundary where a Discord message becomes model input.

        A hidden message (blocked author, or an addressed-only member's
        message not addressed to the bot) becomes a BlockedMessage carrying
        nothing but its position; other messages lose mentions of blocked
        users.
        """
        author = record["author"]
        addressed = addressed_to_bot(record, self.identities, referenced_author_id)
        if self._hidden(record, addressed):
            return BlockedMessage()
        mentions = record.get("mentions", ())
        member = record.get("member") or {}
        display = (
            member.get("nick")
            or author.get("global_name")
            or author.get("username")
            or str(author["id"])
        )
        reference = record.get("message_reference") or {}
        reaction_counts = {
            reaction["emoji"].get("name") or str(reaction["emoji"].get("id")): int(
                reaction.get("count", 0)
            )
            for reaction in record.get("reactions", ())
        }
        return ChannelMessage(
            id=str(record["id"]),
            timestamp=datetime.fromisoformat(
                record["timestamp"].replace("Z", "+00:00")
            ),
            author_id=str(author["id"]),
            author_name=author.get("username") or str(author["id"]),
            author_display=display,
            is_bot=bool(author.get("bot", False)),
            content=self._without_blocked_ids(record.get("content") or ""),
            reply_to_id=(
                str(reference["message_id"])
                if reference.get("message_id") is not None
                and not self._replies_to_hidden(record)
                else None
            ),
            mention_user_ids=tuple(
                str(user["id"]) for user in mentions if not self._blocked(user["id"])
            ),
            mention_everyone=bool(record.get("mention_everyone", False)),
            attachment_count=len(record.get("attachments", ())),
            attachments=tuple(
                self._attachment(item) for item in record.get("attachments", ())
            ),
            sticker_count=len(record.get("sticker_items", ())),
            message_type=int(record.get("type", 0)),
            reaction_counts=reaction_counts,
            addressed_to_bot=addressed,
            edited_at=(
                datetime.fromisoformat(
                    record["edited_timestamp"].replace("Z", "+00:00")
                )
                if record.get("edited_timestamp")
                else None
            ),
            roles=tuple(
                role_names[role_id]
                for role_id in member.get("roles", ())
                if role_id in role_names
            ),
        )

    async def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        for attempt in range(4):
            try:
                response = await self._client.request(method, path, **kwargs)
            except httpx.HTTPError as error:
                raise DiscordRESTError(
                    None, f"{method} {path}: {type(error).__name__}"
                ) from error
            if response.status_code != 429:
                break
            if attempt == 3:
                break
            try:
                delay = float(response.json().get("retry_after", 1))
            except (TypeError, ValueError):
                delay = 1
            await asyncio.sleep(min(60, max(0, delay)))
        if response.status_code >= 400:
            # Status and Discord's numeric error code only: an error body can
            # echo the message text it rejected.
            raise DiscordRESTError(
                response.status_code,
                f"{method} {path} -> {response.status_code}"
                f" (code {_discord_error_code(response)})",
            )
        return response
