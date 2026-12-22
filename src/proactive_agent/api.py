"""Authenticated application REST client for all durable worker data."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

import httpx

from proactive_agent.contracts import (
    BlockedUsersList,
    DueWake,
    EnabledChannel,
    HistorySnapshot,
    ScheduledWake,
)

WAKES = "/proactive-wakes/v1"


class ApplicationAPIError(Exception):
    def __init__(self, status_code: int | None, message: str):
        super().__init__(message)
        self.status_code = status_code


class ApplicationAPI:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 15,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "SmarterDev-ProactiveAgent/1.0",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            timeout=timeout,
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def validate_credentials(self) -> bool:
        response = await self._request("POST", "/auth/validate")
        return bool(response.json().get("valid"))

    async def list_enabled_channels(self, guild_id: str) -> tuple[EnabledChannel, ...]:
        # ``forums`` says this worker runs a whole forum's posts (#248); a
        # worker that does not ask is never shown a forum's row.
        response = await self._request(
            "GET",
            f"/guilds/{guild_id}/proactive-settings",
            params={"forums": "true"},
        )
        return tuple(EnabledChannel.model_validate(item) for item in response.json())

    async def get_channel_settings(
        self, guild_id: str, channel_id: str
    ) -> dict[str, Any] | None:
        """One channel's own settings row, on or off; None when it has none."""
        response = await self._request(
            "GET",
            f"/guilds/{guild_id}/channels/{channel_id}/proactive-settings",
            allow_not_found=True,
        )
        return None if response is None else response.json()

    async def file_operation(
        self, guild_id: str, operation: str, payload: dict
    ) -> dict:
        """Keep all file data in the body. Only known error messages reach the model."""
        path = f"/proactive-files/v1/guilds/{guild_id}/{operation}"
        response = await self._client.post(path, json=payload)
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, dict):
                return result
        elif response.status_code in (400, 403, 404, 409, 422):
            detail = response.json().get("detail")
            if isinstance(detail, str) and detail in {
                "No such file.",
                "That path isn't available.",
                "Use relative paths without empty, . or .. segments or control characters.",
                "Paths are limited to 200 characters.",
                "File contents are limited to 20,000 characters.",
                "That change can't be saved because the file would be too large. Use another file.",
                "File contents cannot contain NUL.",
                "At most 200 files per guild.",
                "Cannot save this text.",
                "old_text must be nonempty.",
                "No match for old_text.",
                "Multiple matches. Specify more text or set replace_all.",
            }:
                return {"error": detail}
            if response.status_code == 422:
                return {
                    "error": "Invalid request. Use start_line >= 1 and limit between 1 and 200."
                }
        raise ApplicationAPIError(response.status_code, "Files unavailable.")

    async def schedule_wake(self, guild_id: str, payload: dict) -> ScheduledWake:
        response = await self._request(
            "POST", f"{WAKES}/guilds/{guild_id}", json=payload
        )
        return ScheduledWake.model_validate(response.json())

    async def list_scheduled_wakes(self, guild_id: str) -> list[ScheduledWake]:
        response = await self._request(
            "GET", f"{WAKES}/guilds/{guild_id}", params={"recurring": True}
        )
        return [
            w
            for row in response.json()
            if (w := ScheduledWake.model_validate(row)).guild_id == guild_id
        ]

    async def cancel_scheduled_wake(self, guild_id: str, key: UUID) -> bool:
        response = await self._request("DELETE", f"{WAKES}/guilds/{guild_id}/{key}")
        return response.json() is True

    async def due_wakes(self, after: str = "") -> list[DueWake]:
        response = await self._request(
            "POST",
            f"{WAKES}/due",
            params={"after": after, "recurring": True},
            allow_not_found=True,
        )
        if response is None:  # Web hasn't rolled out v1 yet.
            return []
        return [DueWake.model_validate(row) for row in response.json()]

    async def claim_wake(self, due: DueWake) -> ScheduledWake | None:
        response = await self._request(
            "POST",
            f"{WAKES}/guilds/{due.guild_id}/{due.id}/claim",
            params={"recurring": True},
        )
        row = response.json()
        if row is None:
            return None
        wake = ScheduledWake.model_validate(row)
        if (wake.guild_id, wake.channel_id, wake.id) != (
            due.guild_id,
            due.channel_id,
            due.id,
        ) or not wake.attempts:
            raise ApplicationAPIError(None, "Mismatched scheduled wake claim")
        return wake

    async def finish_wake(self, wake: ScheduledWake, *, success: bool) -> None:
        # A stale retry, cancellation or purge is already settled (200 false).
        params = {"attempt": wake.attempts, "success": success}
        if wake.run_id is not None:
            params["run_id"] = str(wake.run_id)
        await self._request(
            "POST",
            f"{WAKES}/guilds/{wake.guild_id}/{wake.id}/finish",
            params=params,
        )

    async def get_history(self, guild_id: str) -> HistorySnapshot | None:
        response = await self._request(
            "GET",
            f"/guilds/{guild_id}/proactive-agent/history",
            allow_not_found=True,
        )
        if response is None:
            return None
        body = response.json()
        return HistorySnapshot.model_validate(
            {
                "schema_version": body["schema_version"],
                "guild_id": body["guild_id"],
                "revision": body["revision"],
                "checksum": body["checksum"],
                "history": body["history"],
            }
        )

    async def put_history(self, snapshot: HistorySnapshot) -> None:
        await self._request(
            "PUT",
            f"/guilds/{snapshot.guild_id}/proactive-agent/history",
            json={
                "schema_version": snapshot.schema_version,
                "revision": snapshot.revision,
                "checksum": snapshot.checksum,
                "history": snapshot.history,
            },
        )

    async def set_watch_addendum(
        self,
        *,
        guild_id: str,
        channel_id: str,
        enabled: bool,
        watch_addendum: str,
    ) -> dict[str, Any]:
        response = await self._request(
            "PUT",
            f"/guilds/{guild_id}/channels/{channel_id}/proactive-settings",
            json={"enabled": enabled, "watch_addendum": watch_addendum},
        )
        return response.json()

    async def record_usage(
        self,
        *,
        guild_id: str,
        wake_id: str,
        metered_at: datetime,
        passive: bool,
        responses: int,
        entries: list[dict],
        wake: dict | None = None,
    ) -> None:
        """Report one attempt's spend. ``wake`` says what woke the agent and
        what the wake did (ids and counts only); a server from before #528
        ignores the key, so it is safe to send before the server rolls."""
        await self._request(
            "POST",
            f"/guilds/{guild_id}/channels/guild-wide/proactive-settings/usage",
            json={
                "wake_id": wake_id,
                "metered_at": metered_at.isoformat(),
                "passive": passive,
                "responses": responses,
                "entries": entries,
                **({"wake": wake} if wake is not None else {}),
            },
        )

    async def get_blocked_users(self) -> BlockedUsersList:
        response = await self._request(
            "GET", "/privacy/blocked-users", params={"visibility_version": "2"}
        )
        return BlockedUsersList.model_validate(response.json())

    async def post_privacy_ack(
        self,
        run_id: str,
        *,
        component: str,
        guild_id: str,
        outcome: str,
        stores: list[str],
        detail: str,
        name_hits: dict[str, int] | None = None,
        tombstoned: bool = False,
        unchecked_names: int = 0,
        done_record: str = "not_written",
    ) -> bool:
        """Report one guild's purge outcome; False when the run is unknown."""
        response = await self._request(
            "POST",
            f"/privacy/purges/{run_id}/acks",
            allow_not_found=True,
            json={
                "component": component,
                "guild_id": guild_id,
                "outcome": outcome,
                "stores": stores,
                "detail": detail[:500],
                "name_hits": dict(name_hits or {}),
                "tombstoned": tombstoned,
                "unchecked_names": unchecked_names,
                "done_record": done_record,
            },
        )
        return response is not None

    async def get_memory(self, guild_id: str) -> dict[str, Any] | None:
        response = await self._request(
            "GET", f"/guilds/{guild_id}/chat-memory", allow_not_found=True
        )
        return None if response is None else response.json()

    async def dream_guilds(self) -> dict[str, Any] | None:
        """Guilds that need tonight's dream; None when the application
        predates agent-run dreams."""
        response = await self._request(
            "GET", "/chat-memory/dream/guilds", allow_not_found=True
        )
        return None if response is None else response.json()

    async def dream_inputs(self, guild_id: str) -> dict[str, Any] | None:
        """Everything this guild's dream reads (smarter-dev #454)."""
        response = await self._request(
            "GET", f"/guilds/{guild_id}/chat-memory/dream", allow_not_found=True
        )
        return None if response is None else response.json()

    async def submit_dream(
        self, guild_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        response = await self._request(
            "POST", f"/guilds/{guild_id}/chat-memory/dream", json=payload
        )
        return response.json()

    async def save_memory_note(
        self, guild_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        response = await self._request(
            "POST", f"/guilds/{guild_id}/chat-memory/notes", json=payload
        )
        return response.json()

    async def list_recipes(self, guild_id: str) -> dict[str, Any] | None:
        """The guild's enabled recipes, previews only (#267); None when the
        application predates recipes."""
        response = await self._request(
            "GET", f"/guilds/{guild_id}/proactive-recipes", allow_not_found=True
        )
        return None if response is None else response.json()

    async def open_recipe(self, guild_id: str, name: str) -> dict[str, Any] | None:
        """One enabled recipe whole; None when it is unknown or switched off
        (or the application predates recipes)."""
        response = await self._request(
            "GET",
            f"/guilds/{guild_id}/proactive-recipes/by-name",
            params={"name": name},
            allow_not_found=True,
        )
        return None if response is None else response.json()

    async def reserve_search_preview(self, query: str) -> dict[str, Any]:
        return (
            await self._request("POST", "/search-previews", json={"query": query})
        ).json()

    async def complete_search_preview(
        self, preview_id: str, results: list[dict[str, str]]
    ) -> None:
        await self._request(
            "PUT", f"/search-previews/{preview_id}", json={"results": results}
        )

    async def fail_search_preview(self, preview_id: str) -> None:
        await self._request("POST", f"/search-previews/{preview_id}/failed")

    async def list_handlers(
        self, channel_id: str, *, include_scripts: bool = False
    ) -> list[dict[str, Any]]:
        response = await self._request(
            "GET",
            "/handlers",
            params={
                "channel_id": channel_id,
                "include_scripts": str(include_scripts).lower(),
            },
        )
        return list(response.json())

    async def create_handler(self, payload: dict[str, Any]) -> dict[str, Any]:
        return (await self._request("POST", "/handlers", json=payload)).json()

    async def update_handler(
        self, handler_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        return (
            await self._request("PUT", f"/handlers/{handler_id}", json=payload)
        ).json()

    async def delete_handler(self, handler_id: str) -> bool:
        response = await self._request(
            "DELETE", f"/handlers/{handler_id}", allow_not_found=True
        )
        return response is not None

    async def image_quota(self, guild_id: str) -> dict[str, Any]:
        return (
            await self._request(
                "GET", "/image-generations/quota", params={"guild_id": guild_id}
            )
        ).json()

    async def reserve_image(self, guild_id: str) -> dict[str, Any]:
        return (
            await self._request(
                "POST", "/image-generations/reserve", json={"guild_id": guild_id}
            )
        ).json()

    async def release_image(self, guild_id: str) -> None:
        await self._request(
            "POST", "/image-generations/release", json={"guild_id": guild_id}
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        allow_not_found: bool = False,
        **kwargs,
    ) -> httpx.Response | None:
        try:
            response = await self._client.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            raise ApplicationAPIError(
                None, f"{method} {path}: {type(error).__name__}"
            ) from error
        if allow_not_found and response.status_code == 404:
            return None
        if response.status_code >= 400:
            # Status only: a rejected history PUT's body can echo the
            # messages it was sent.
            raise ApplicationAPIError(
                response.status_code, f"{method} {path} -> {response.status_code}"
            )
        return response
