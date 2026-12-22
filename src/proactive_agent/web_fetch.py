"""Web fetch utilities used by the chat agent's `web_read` tool.

Pulled out of the legacy `agents/tools.py` so the helpers remain
test-importable while the old agent module gets rewritten.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from proactive_agent import safe_fetch
from proactive_agent.credentials import get_credential

logger = logging.getLogger(__name__)

# A Discord attachment link's query is a signature that opens the file.
_SIGNED_QUERY = re.compile(r"(discordapp\.(?:com|net)/[^?\s\"]*)\?[^\s\"]*")

# A backslash counts only as part of an encoded ``&``; any other belongs to the
# text around the link, as in an encoded newline or quote.
_QUERY_CHAR = r"(?:[A-Za-z0-9_=&%.-]|\\+u0026)"

_ATTACHMENT_SIGNATURE = re.compile(
    r"((?:cdn|media)\.discordapp\.(?:com|net)\.?(?::\d+)?/+"
    r"(?:ephemeral-)?attachments/[^?\s\"'<>]*)\?" + _QUERY_CHAR + "*",
    re.IGNORECASE,
)
# The same link typed with spaces or quotes in its filename. The path may run
# on into prose here, so only a query holding the signature itself counts.
_SPACED_ATTACHMENT_SIGNATURE = re.compile(
    r"((?:cdn|media)\.discordapp\.(?:com|net)\.?(?::\d+)?/+"
    r"(?:ephemeral-)?attachments/(?:(?!://)[^?\n]){0,300}?)"
    r"\?" + _QUERY_CHAR + r"*?(?:\b|(?<=\\u0026))hm=" + _QUERY_CHAR + "*",
    re.IGNORECASE,
)
_ATTACHMENT_MENTION = re.compile(
    r"(?:cdn|media)\.discordapp\.(?:com|net).*attachments", re.DOTALL
)
# Characters a URL parser may drop, so they can't separate the parts of a link.
_IGNORED_IN_LINKS = re.compile(r"[^!-~]")
# Decoding a link takes time that grows with the square of its length.
MAX_LINK_CHARS = 8192


def mentions_attachment(url: str) -> bool:
    """Whether a Discord attachment link is anywhere in this one, however it
    is nested or encoded. A link too long to check counts as one."""
    if len(url) > MAX_LINK_CHARS:
        return True
    # Each decoding that changes the text shortens it, so this ends.
    while (decoded := unquote(url)) != url:
        url = decoded
    url = unicodedata.normalize("NFKC", url).replace("\u3002", ".").lower()
    url = _IGNORED_IN_LINKS.sub("", url)
    return _ATTACHMENT_MENTION.search(url.replace("\\", "/")) is not None


def strip_link_signatures(text: str) -> str:
    """The text with every Discord attachment link's signature removed."""
    text = _ATTACHMENT_SIGNATURE.sub(r"\1", text)
    return _SPACED_ATTACHMENT_SIGNATURE.sub(r"\1", text)


def loggable(url: str) -> str:
    """The URL as it may be logged: no attachment signature."""
    return _SIGNED_QUERY.sub(r"\1", url)


class _RedactSignedLinks(logging.Filter):
    """httpx logs every request's URL at INFO."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                loggable(str(arg)) if "discordapp." in str(arg) else arg
                for arg in record.args
            )
        return True


logging.getLogger("httpx").addFilter(_RedactSignedLinks())

USER_AGENT = "Smarter Dev Discord Bot - admin@smarter.dev"

MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024
# A reader service's JSON about a page.
_MAX_SERVICE_BYTES = 5 * 1024 * 1024
_PDF_WORKER = Path(__file__).with_name("pdf_worker.py")
_PDF_SECONDS = 30

_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def is_youtube_url(url: str) -> bool:
    """Return True if the URL points at a YouTube video page."""
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    return hostname in ("www.youtube.com", "youtube.com", "youtu.be", "m.youtube.com")


async def fetch_via_jina(url: str) -> dict[str, str] | None:
    """Fetch a URL via Jina Reader, returning markdown content.

    Returns dict with keys ``title``, ``description``, ``content``, ``url``
    on success, or ``None`` on failure. An attachment link is never sent: Jina
    is an outside service and the link opens a member's file.
    """
    if mentions_attachment(url):
        return None
    api_key = get_credential("jina-api-key")
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = await safe_fetch.fetch(
            f"https://r.jina.ai/{url}",
            max_bytes=_MAX_SERVICE_BYTES,
            headers=headers,
        )
        if resp.status != 200:
            logger.debug("Jina Reader returned %s for %s", resp.status, loggable(url))
            return None
        data = json.loads(resp.data).get("data", {})
        return {
            "title": data.get("title", ""),
            "description": data.get("description", ""),
            "content": data.get("content", ""),
            "url": data.get("url", url),
        }
    except Exception as e:
        logger.debug("Jina Reader failed for %s: %s", loggable(url), type(e).__name__)
        return None


async def fetch_youtube_metadata(url: str) -> dict[str, str]:
    """Fetch YouTube video metadata via Jina Reader + oEmbed.

    Returns a dict with optional ``title``, ``author``, ``description`` keys.
    """
    metadata: dict[str, str] = {}
    try:
        jina_data = await fetch_via_jina(url)
        if jina_data:
            if jina_data["title"]:
                metadata["title"] = jina_data["title"]
            if jina_data["description"]:
                metadata["description"] = jina_data["description"]

        oembed = await safe_fetch.fetch(
            f"https://www.youtube.com/oembed?url={quote(url, safe='')}&format=json",
            max_bytes=_MAX_SERVICE_BYTES,
        )
        if oembed.status == 200:
            data = json.loads(oembed.data)
            metadata["author"] = data.get("author_name", "")
            if "title" not in metadata and data.get("title"):
                metadata["title"] = data["title"]
    except Exception as e:
        logger.debug(
            "Could not fetch YouTube metadata for %s: %s",
            loggable(url),
            type(e).__name__,
        )
    return metadata


async def fetch_bytes(
    url: str,
    *,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    gate: safe_fetch.Gate | None = None,
) -> safe_fetch.Fetched | None:
    """Download a URL through ``safe_fetch``.

    Returns None when the server does not answer with the file; raises
    FetchRefused when it must not or cannot be taken in. ``content_type`` is
    the bare type without params and may be empty.
    """
    try:
        fetched = await safe_fetch.fetch(
            url, max_bytes=max_bytes, gate=gate, headers={"User-Agent": USER_AGENT}
        )
    except safe_fetch.FetchRefused:
        raise
    except Exception as e:
        logger.debug("fetch_bytes failed for %s: %s", loggable(url), type(e).__name__)
        return None
    return fetched if fetched.status == 200 else None


async def follow_redirects(url: str, *, gate: safe_fetch.Gate) -> str | None:
    """Where the URL's redirects end, each hop checked; None when the server
    cannot be reached."""
    try:
        fetched = await safe_fetch.fetch(
            url,
            max_bytes=0,
            gate=gate,
            headers={"User-Agent": USER_AGENT},
            body=False,
        )
    except safe_fetch.FetchRefused:
        raise
    except Exception as e:
        logger.debug("no answer from %s: %s", loggable(url), type(e).__name__)
        return None
    return fetched.url


async def extract_pdf(data: bytes, stop_at: int) -> tuple[str, bool] | None:
    """``(text, complete)`` of a PDF, read in a limited child process; None
    when it could not be read within the limits."""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(_PDF_WORKER),
        str(stop_at),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        # The parser needs none of the worker's secrets.
        env={},
    )
    try:
        async with asyncio.timeout(_PDF_SECONDS):
            output, _ = await process.communicate(data)
        if process.returncode != 0:
            return None
        result = json.loads(output)
        return result["text"], result["complete"]
    except (TimeoutError, ValueError, KeyError, OSError):
        return None
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def fetch_pdf_text(
    url: str, max_chars: int = 20_000, *, gate: safe_fetch.Gate | None = None
) -> str | None:
    """Download a PDF and extract plain text, truncated to ``max_chars``;
    None on failure. Raises FetchRefused like ``fetch_bytes``."""
    fetched = await fetch_bytes(url, gate=gate)
    if fetched is None:
        return None
    extracted = await extract_pdf(fetched.data, max_chars)
    return None if extracted is None else extracted[0][:max_chars]


def strip_html(html: str) -> str:
    """Fallback HTML→text used only when Jina is unavailable."""
    cleaned = _SCRIPT_STYLE_RE.sub("", html)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


__all__ = [
    "MAX_DOWNLOAD_BYTES",
    "MAX_LINK_CHARS",
    "USER_AGENT",
    "_HTML_TAG_RE",
    "_SCRIPT_STYLE_RE",
    "extract_pdf",
    "fetch_bytes",
    "fetch_pdf_text",
    "fetch_via_jina",
    "fetch_youtube_metadata",
    "follow_redirects",
    "is_youtube_url",
    "mentions_attachment",
    "strip_html",
    "strip_link_signatures",
]
