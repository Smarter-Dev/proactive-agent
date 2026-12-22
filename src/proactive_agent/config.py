"""Worker configuration loaded entirely from environment variables."""

from __future__ import annotations

from typing import Any, Self

from pydantic import AwareDatetime, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from proactive_agent.credentials import get_credential


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    redis_url: str = "redis://localhost:6379/0"
    api_base_url: str = "http://localhost:8000/api"
    # Opus and Haiku 5.5 have used the direct Anthropic key since
    # 2026-10-17 (smarter-dev #199); production sets PROACTIVE_AGENT_MODEL in
    # the smarter-dev ConfigMap too. The summarizer was OpenRouter's retired
    # GPT-5.6 Luna, which nothing overrode.
    proactive_agent_model: str = "claude-opus-5-6"
    proactive_skim_model: str = "z-ai/glm-5.3-flash"
    proactive_web_summarizer_model: str = "claude-haiku-5-5"
    # The Google account is unfunded, and Claude is covered by API credits, so
    # internal models are Claude unless Claude cannot do the job. The web
    # summarizer fallback is Sonnet (a different tier from the Haiku primary).
    # The handler authors and judges sandbox code, hence Opus; the image
    # reviewer only reads a prompt, hence Haiku. The media reader hears audio,
    # which Claude cannot, so audio (and bmp, which Anthropic rejects) stay on
    # the one catalogue Gemini while images go to Claude. Image generation
    # stays Gemini (Claude has no image output).
    proactive_web_summarizer_fallback_model: str = "claude-sonnet-5-5"
    proactive_handler_model: str = "claude-opus-5-6"
    proactive_image_reviewer_model: str = "claude-haiku-5-5"
    proactive_media_reader_model: str = "gemini-3.5-flash-lite"
    proactive_media_reader_image_model: str = "claude-haiku-5-5"
    proactive_worker_concurrency: int = Field(8, ge=1, le=128)
    proactive_history_debounce_seconds: float = Field(5, ge=0, le=300)
    proactive_history_flush_timeout_seconds: float = Field(10, gt=0, le=300)
    proactive_lease_seconds: int = Field(180, ge=30, le=3600)
    proactive_reclaim_idle_seconds: int = Field(240, ge=30, le=86400)
    proactive_max_attempts: int = Field(5, ge=1, le=100)
    proactive_health_port: int = Field(8080, ge=1, le=65535)
    # The agent runs the nightly dream itself (smarter-dev #454). Off until the
    # web endpoints are live; the smarter-dev cron dreams meanwhile.
    proactive_dream_enabled: bool = False
    # Qubit, the bot's second identity (bot_identities.py), from the shared
    # ConfigMap. Both empty: one bot, as before. A bad value stops startup, so
    # a rollout keeps the old pod rather than running with half an identity.
    qubit_user_id: str = Field("", pattern=r"^([1-9][0-9]{16,19})?$")
    qubit_switched_at: AwareDatetime | None = None
    # Channels Qubit posts in before the cutoff is set (sender.py): ids with
    # commas between. A thread needs its own id here.
    qubit_test_channel_ids: str = Field(
        "", pattern=r"^\s*([1-9][0-9]{16,19}(\s*,\s*[1-9][0-9]{16,19})*)?\s*$"
    )
    log_level: str = "INFO"

    @field_validator("qubit_switched_at", mode="before")
    @classmethod
    def blank_cutoff_is_unset(cls, value: Any) -> Any:
        return None if value == "" else value

    @model_validator(mode="after")
    def cutoff_needs_qubit(self) -> Self:
        if self.qubit_switched_at is not None and not self.qubit_user_id:
            raise ValueError("QUBIT_SWITCHED_AT needs QUBIT_USER_ID")
        if self.qubit_test_channels and not self.qubit_user_id:
            raise ValueError("QUBIT_TEST_CHANNEL_IDS needs QUBIT_USER_ID")
        return self

    @property
    def qubit_test_channels(self) -> frozenset[str]:
        ids = (part.strip() for part in self.qubit_test_channel_ids.split(","))
        return frozenset(filter(None, ids))

    # Credentials are not settings fields: pydantic-settings would fill them
    # from the plain env names and .env. They come only from the opaque env vars.
    @property
    def proactive_agent_api_key(self) -> str:
        return get_credential("proactive-agent-api-key")

    @property
    def discord_bot_token(self) -> str:
        return get_credential("discord-bot-token")

    @property
    def qubit_bot_token(self) -> str:
        return get_credential("qubit-bot-token")

    def require_runtime_secrets(self) -> None:
        missing = [
            name
            for name, value in (
                ("proactive-agent-api-key", self.proactive_agent_api_key),
                ("discord-bot-token", self.discord_bot_token),
            )
            if not value
        ]
        if missing:
            raise ValueError(f"missing required settings: {', '.join(missing)}")
