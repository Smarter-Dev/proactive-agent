"""What ``web_read`` needs beyond a summary: Discord attachment links and the
raw content of an image, text file, page or PDF."""

from __future__ import annotations

import asyncio
import io
import re
import time
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import pdfplumber
from PIL import Image

from proactive_agent import web_fetch

# The longest text a raw read returns: about 10,000 tokens, a tenth of the
# history budget. Long articles, READMEs and source files fit; anything longer
# is what the summary is for.
RAW_TEXT_LIMIT = 40_000
# All the raw text one wake may take in: the reads stay in context until it ends.
RAW_TEXT_PER_WAKE = 160_000
# Past 20 images a request has tighter size rules, and each is re-sent on
# every later request of the wake.
RAW_IMAGES_PER_WAKE = 10
# Claude's per-image limit is 10 MB of base64, three quarters of that raw.
RAW_IMAGE_BYTES = 7_500_000
RAW_IMAGE_SIDE = 8000
# A PDF this far over the text limit is not counted to its end.
_PDF_COUNT_LIMIT = 5 * RAW_TEXT_LIMIT

_ATTACHMENT_HOSTS = {"cdn.discordapp.com", "media.discordapp.net"}
_ATTACHMENT_PATH = re.compile(
    r"^/(?:ephemeral-)?attachments/([0-9]{1,22})/([0-9]{1,22})/[^/]+$"
)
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


def discord_attachment(url: str) -> tuple[str, str] | None:
    """``(channel_id, attachment_id)`` of a Discord attachment link."""
    parsed = urlparse(url)
    if (parsed.hostname or "").lower() not in _ATTACHMENT_HOSTS:
        return None
    match = _ATTACHMENT_PATH.match(parsed.path)
    return (match[1], match[2]) if match else None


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


def _image(data: bytes) -> RawContent | None:
    """The image checked as Claude will take it; None for other bytes. A
    request with a picture Claude refuses fails the whole wake, so it is
    decoded here first."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            media_type = _IMAGE_FORMATS.get(image.format or "")
            width, height = image.size
            if media_type is None:
                raise RawReadError(
                    "raw_unsupported",
                    "Only jpeg, png, gif and webp images can be seen raw.",
                )
            if len(data) > RAW_IMAGE_BYTES:
                raise RawReadError(
                    "too_large",
                    f"The image is {len(data):,} bytes; a raw image is limited to "
                    f"{RAW_IMAGE_BYTES:,}.",
                )
            if max(width, height) > RAW_IMAGE_SIDE:
                raise RawReadError(
                    "too_large",
                    f"The image is {width}x{height} pixels; a raw image is "
                    f"limited to {RAW_IMAGE_SIDE} on each side.",
                )
            image.load()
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


def _pdf(data: bytes) -> RawContent:
    pages: list[str] = []
    length = 0
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for number, page in enumerate(pdf.pages, start=1):
                pages.append(page.extract_text() or "")
                page.close()
                length += len(pages[-1]) + (2 if number > 1 else 0)
                if length > _PDF_COUNT_LIMIT and number < len(pdf.pages):
                    raise _too_long(length, at_least=True)
    except RawReadError:
        raise
    except Exception as error:
        raise RawReadError("unreadable", "The PDF could not be read.") from error
    return _text("\n\n".join(pages))


async def read_raw(url: str) -> RawContent:
    """The thing at ``url`` itself, or a RawReadError saying why not."""
    if web_fetch.is_youtube_url(url) or _extension(url) in _AUDIO_VIDEO_EXTENSIONS:
        raise _no_audio_video()
    attached = discord_attachment(url) is not None
    fetched = await web_fetch.fetch_bytes(url)
    if fetched is None:
        if attached:
            raise RawReadError(
                "fetch_failed",
                "The file could not be downloaded (gone, or over 20 MB).",
            )
        return await _page(url)
    data, content_type = fetched
    content_type = content_type.lower()
    if content_type.startswith(("audio/", "video/")):
        raise _no_audio_video()
    if data.startswith(b"%PDF-") or content_type == "application/pdf":
        return await asyncio.to_thread(_pdf, data)
    image = await asyncio.to_thread(_image, data)
    if image is not None:
        return image
    if content_type.startswith("image/") and content_type != "image/svg+xml":
        raise RawReadError(
            "raw_unsupported",
            "Only jpeg, png, gif and webp images can be seen raw.",
        )
    # A web page reads as its text; an attached .html file is a file.
    if content_type in ("text/html", "application/xhtml+xml") and not attached:
        return await _page(url)
    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = "\0"
    if "\0" in content:
        raise RawReadError(
            "raw_unsupported", "That is not an image, a PDF or readable text."
        )
    return _text(content)


async def _page(url: str) -> RawContent:
    page = await web_fetch.fetch_via_jina(url)
    if page is None:
        raise RawReadError("fetch_failed", "The page could not be fetched.")
    return _text(page.get("content", ""))
