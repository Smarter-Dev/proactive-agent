"""What ``web_read`` needs beyond a summary: Discord attachment links and the
raw content of an image, text file, page or PDF."""

from __future__ import annotations

import asyncio
import io
import re
import threading
import time
from dataclasses import dataclass
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from PIL import Image

from proactive_agent import safe_fetch, web_fetch
from proactive_agent.pictures import (
    PictureLimit,
    fitted_size,
    picture_limit,
    shrunk,
)
from proactive_agent.safe_fetch import FetchRefused

# The longest text a raw read returns: about 10,000 tokens, a tenth of the
# history budget. Long articles, READMEs and source files fit; anything longer
# is what the summary is for.
RAW_TEXT_LIMIT = 40_000
# All the raw text one wake may take in: the reads stay in history until
# compaction folds them.
RAW_TEXT_PER_WAKE = 160_000
# Past 20 images a request has tighter size rules, and each is re-sent on
# every later request until compaction folds it.
RAW_IMAGES_PER_WAKE = 10
# And their bytes, after any resize: with what history may already hold
# (pictures.HISTORY_BYTES) the saved history stays under the web API's cap.
RAW_IMAGE_BYTES_PER_WAKE = 4_000_000
# Raw downloads one wake may start, counted before each, whatever comes back.
RAW_FETCHES_PER_WAKE = 20
# Claude's per-image limit is 10 MB of base64, three quarters of that raw.
RAW_IMAGE_BYTES = 7_500_000
RAW_IMAGE_SIDE = 8000
# Decoding takes four bytes a pixel: about 100 MB at this size.
RAW_IMAGE_PIXELS = 25_000_000
# A PDF this far over the text limit is not counted to its end.
_PDF_COUNT_LIMIT = 5 * RAW_TEXT_LIMIT

_ATTACHMENT_HOSTS = {"cdn.discordapp.com", "media.discordapp.net"}
_ATTACHMENT_FOLDERS = {"attachments", "ephemeral-attachments"}
# Links that carry another link in their path: Discord's image proxy and the
# page reader.
_PROXY_HOST = re.compile(r"images-ext-[0-9]+\.discordapp\.net")
_READER_HOST = "r.jina.ai"
_READER_DOMAIN = "jina.ai"
_SNOWFLAKE = re.compile(r"[0-9]{1,22}")
_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})
_DECODING = threading.Lock()
_IMAGE_FORMATS = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "MPO": "image/jpeg",
    "GIF": "image/gif",
    "WEBP": "image/webp",
}
_AUDIO_VIDEO_EXTENSIONS = frozenset(
    {
        ".aac",
        ".aiff",
        ".avi",
        ".flac",
        ".m4a",
        ".m4v",
        ".mkv",
        ".mov",
        ".mp3",
        ".mp4",
        ".oga",
        ".ogg",
        ".opus",
        ".wav",
        ".webm",
    }
)


def _wrapped(url: str) -> str | None:
    """The link a proxy or page reader link carries; None for other links."""
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError, ValueError):
        return None
    host = parsed.host.lower().rstrip(".")
    path = parsed.raw_path.decode()
    if host == _READER_HOST:
        inner = path.lstrip("/")
        if inner.lower().startswith(("http%3a", "https%3a")):
            inner = unquote(inner)
        scheme = re.match(r"(https?):/*", inner, re.IGNORECASE)
        if scheme is None:
            return f"https://{inner}"
        return f"{scheme[1]}://{inner[scheme.end() :]}"
    if not _PROXY_HOST.fullmatch(host):
        return None
    # /external/<digest>/[<encoded query>/]<scheme>/<host>/<path>
    parts = path.split("?", 1)[0].split("/")
    if len(parts) < 6 or parts[1] != "external":
        return None
    query, rest = "", parts[3:]
    if rest[0].lower().startswith("%3f"):
        query, rest = unquote(rest[0]), rest[1:]
    if rest[0] not in ("http", "https"):
        return None
    return f"{rest[0]}://{'/'.join(rest[1:])}{query}"


def _unwrapped(url: str) -> str:
    """The Discord attachment link inside a proxy or page reader link, so the
    file is judged, and read, as itself; any other link as it is."""
    inner = url
    # Each step is shorter than the last, or close to it; a few are plenty.
    for _ in range(4):
        step = _wrapped(inner)
        if step is None:
            break
        inner = step
    return inner if inner != url and _attachment_path(inner) else url


def _is_proxy(url: str) -> bool:
    try:
        host = httpx.URL(url).host.lower().rstrip(".")
    except (httpx.InvalidURL, TypeError, ValueError):
        return False
    if host == _READER_DOMAIN or host.endswith(f".{_READER_DOMAIN}"):
        return True
    return _PROXY_HOST.fullmatch(host) is not None


def _attachment_path(url: str) -> tuple[str, list[str]] | None:
    """``(host, path segments)`` of a link into Discord's attachment folders,
    however it is spelled: the host as httpx would connect to it, the path
    decoded with empty and dot segments resolved."""
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError, ValueError):
        return None
    host = parsed.host.lower().rstrip(".")
    if host not in _ATTACHMENT_HOSTS:
        return None
    segments: list[str] = []
    for segment in parsed.path.replace("\\", "/").split("/"):
        if segment == "..":
            del segments[-1:]
        elif segment not in ("", "."):
            segments.append(segment)
    if not any(part.lower() in _ATTACHMENT_FOLDERS for part in segments):
        return None
    return host, segments


def _unusable() -> FetchRefused:
    return FetchRefused(
        "attachment_unavailable", "That attachment link is not a usable one."
    )


def discord_attachment(url: str) -> tuple[str, str] | None:
    """``(channel_id, attachment_id)`` of a Discord attachment link; None for
    other links. An attachment link of a shape nobody can attribute is refused,
    and so is a proxy or reader link that hides one in a spelling not unwrapped.
    """
    found = _attachment_path(_unwrapped(url))
    if found is None:
        if _is_proxy(url) and web_fetch.mentions_attachment(url):
            raise _unusable()
        return None
    _, segments = found
    if (
        len(segments) != 4
        or segments[0] not in _ATTACHMENT_FOLDERS
        or not _SNOWFLAKE.fullmatch(segments[1])
        or not _SNOWFLAKE.fullmatch(segments[2])
    ):
        raise _unusable()
    return segments[1], segments[2]


def canonical_attachment_url(url: str) -> str:
    """An attachment link in its one spelling, signature kept."""
    url = _unwrapped(url)
    host, segments = _attachment_path(url)
    query = httpx.URL(url).query.decode()
    canonical = str(
        httpx.URL(
            scheme=httpx.URL(url).scheme, host=host, path="/" + "/".join(segments)
        )
    )
    return f"{canonical}?{query}" if query else canonical


def unsigned(url: str) -> str:
    """The link without its query: a Discord attachment's signature."""
    return url.split("?", 1)[0].split("#", 1)[0]


def link_expired(url: str) -> bool:
    """Whether a signed attachment link's ``ex`` time (hex seconds) passed."""
    stamp = parse_qs(urlparse(url).query).get("ex")
    try:
        return bool(stamp) and int(stamp[0], 16) < time.time()
    except ValueError:
        return False


@dataclass(frozen=True)
class RawContent:
    """One raw read: an image's bytes, or text."""

    kind: str
    text: str = ""
    data: bytes = b""
    media_type: str = ""
    width: int = 0
    height: int = 0


class RawReadError(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


def _no_audio_video() -> RawReadError:
    return RawReadError(
        "raw_unsupported",
        "Audio and video can't be read raw; leave raw false for a summary.",
    )


def _extension(url: str) -> str:
    filename = urlparse(url).path.rsplit("/", 1)[-1]
    return filename[filename.rfind(".") :].lower() if "." in filename else ""


def _too_long(length: int, *, at_least: bool = False) -> RawReadError:
    size = f"at least {length:,}" if at_least else f"{length:,}"
    return RawReadError(
        "too_long",
        f"The text is {size} characters; a raw read is limited to "
        f"{RAW_TEXT_LIMIT:,}. Nothing was returned: use the summary (raw false).",
    )


def _text(content: str) -> RawContent:
    if not content.strip():
        raise RawReadError("no_content", "There is no text there.")
    if len(content) > RAW_TEXT_LIMIT:
        raise _too_long(len(content))
    return RawContent(kind="text", text=content)


def _image(data: bytes, limit: PictureLimit) -> RawContent | None:
    """The image checked as Claude will take it; None for other bytes. A
    request with a picture Claude refuses fails the whole wake, so it is
    decoded here first, and resized if over the model's ``limit``; otherwise
    its bytes are kept as they are."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            media_type = _IMAGE_FORMATS.get(image.format or "")
            width, height = image.size
            if media_type is None:
                raise RawReadError(
                    "raw_unsupported",
                    "Only jpeg, png, gif and webp images can be seen raw.",
                )
            if width * height > RAW_IMAGE_PIXELS:
                raise RawReadError(
                    "too_large",
                    f"The image is {width}x{height} pixels; a raw image is "
                    f"limited to {RAW_IMAGE_PIXELS:,} pixels.",
                )
            if max(width, height) > RAW_IMAGE_SIDE:
                raise RawReadError(
                    "too_large",
                    f"The image is {width}x{height} pixels; a raw image is "
                    f"limited to {RAW_IMAGE_SIDE} on each side.",
                )
            with _DECODING:
                image.load()
                if fitted_size(width, height, limit) != (width, height):
                    data, media_type, (width, height) = shrunk(
                        image, limit, RAW_IMAGE_BYTES
                    )
            # Measured as it would be sent, after any resize.
            if len(data) > RAW_IMAGE_BYTES:
                raise RawReadError(
                    "too_large",
                    f"The image is {len(data):,} bytes; a raw image is limited to "
                    f"{RAW_IMAGE_BYTES:,}.",
                )
    except RawReadError:
        raise
    except Image.DecompressionBombError as error:
        raise RawReadError(
            "too_large",
            f"The image is over {RAW_IMAGE_SIDE} pixels on a side.",
        ) from error
    except Image.UnidentifiedImageError:
        return None
    except Exception as error:
        raise RawReadError("unreadable", "The image is damaged.") from error
    return RawContent(
        kind="image", data=data, media_type=media_type, width=width, height=height
    )


async def _pdf(data: bytes) -> RawContent:
    extracted = await web_fetch.extract_pdf(data, _PDF_COUNT_LIMIT)
    if extracted is None:
        raise RawReadError("unreadable", "The PDF could not be read within the limits.")
    text, complete = extracted
    if not complete:
        if len(text) > RAW_TEXT_LIMIT:
            raise _too_long(len(text), at_least=True)
        raise RawReadError("too_large", "The PDF has too many pages to read raw.")
    return _text(text)


def looks_like_image(url: str) -> bool:
    return _extension(url) in _IMAGE_EXTENSIONS


async def read_raw(
    url: str,
    gate: safe_fetch.Gate | None = None,
    limit: PictureLimit | None = None,
) -> RawContent:
    """The thing at ``url`` itself, or a RawReadError or FetchRefused saying
    why not. ``gate`` sees every redirect hop, and the page reader's own end.
    A picture is returned within ``limit`` (the high-resolution one if not
    given)."""
    if web_fetch.is_youtube_url(url) or _extension(url) in _AUDIO_VIDEO_EXTENSIONS:
        raise _no_audio_video()
    async with safe_fetch.heavy_slot():
        fetched = await web_fetch.fetch_bytes(url, gate=gate)
        if fetched is None:
            # A redirect may have led to an attachment before the failure.
            if discord_attachment(url) is not None or getattr(
                gate, "saw_attachment", False
            ):
                raise RawReadError("fetch_failed", "The file could not be downloaded.")
            # The page reader may manage a server this can't, but with a
            # restriction in force it only gets a link whose hops were seen.
            if getattr(gate, "restricted", False):
                walked = await web_fetch.follow_redirects(url, gate=gate)
                if walked is None or gate.saw_attachment:
                    raise RawReadError("fetch_failed", "The page could not be fetched.")
            return await _page(url, gate)
        data, final = fetched.data, fetched.url
        content_type = fetched.content_type.lower()
        attached = discord_attachment(final) is not None
        if content_type.startswith(("audio/", "video/")):
            raise _no_audio_video()
        if data.startswith(b"%PDF-") or content_type == "application/pdf":
            return await _pdf(data)
        image = await asyncio.to_thread(
            _image, data, limit or picture_limit(None)
        )
        if image is not None:
            return image
        if content_type.startswith("image/") and content_type != "image/svg+xml":
            raise RawReadError(
                "raw_unsupported",
                "Only jpeg, png, gif and webp images can be seen raw.",
            )
        # A web page reads as its text; an attached .html file is a file.
        if content_type in ("text/html", "application/xhtml+xml") and not attached:
            return await _page(final, gate)
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = "\0"
        if "\0" in content:
            raise RawReadError(
                "raw_unsupported", "That is not an image, a PDF or readable text."
            )
        return _text(content)


async def read_page(
    url: str, gate: safe_fetch.Gate | None = None
) -> dict[str, str] | None:
    """The page reader's answer. It follows redirects of its own, so where it
    says it ended is checked like any other hop."""
    page = await web_fetch.fetch_via_jina(url)
    if page is not None and gate is not None and page.get("url"):
        await gate(page["url"])
    return page


async def _page(url: str, gate: safe_fetch.Gate | None) -> RawContent:
    page = await read_page(url, gate)
    if page is None:
        raise RawReadError("fetch_failed", "The page could not be fetched.")
    return _text(page.get("content", ""))
