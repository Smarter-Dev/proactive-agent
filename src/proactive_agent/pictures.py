"""Pictures in agent history: how large one may be, what it costs and how many
a history may carry.

A picture ``web_read`` returns raw stays in history until compaction folds it,
and is re-sent with every request until then. So one over the model's limit is
resized when it is read, before it is first sent, and compaction also triggers on the pictures a history holds.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass

from PIL import Image, ImageOps
from pydantic_ai import BinaryContent
from pydantic_ai.messages import ModelMessage

# Claude bills a picture by 28 px patches and downsizes one over its model's
# limits (platform.claude.com, "Vision"): a long edge and a token count.
_PATCH_SIDE = 28
_HIGH_RESOLUTION = (2_576, 4_784)
_STANDARD = (1_568, 1_568)
_CLAUDE_VERSION = re.compile(r"claude-[a-z]+-(\d+)(?:-(\d{1,2}))?(?!\d)")
# The web API refuses a saved history over history.SAVE_CAP bytes. A history
# that starts a wake at or under HISTORY_BYTES, base64 included, has room for a
# full wake's raw pictures (5.4 MB as base64, see web_read_sources) and raw
# text, and about 500 KB of file reads; a save carried past the cap by more is
# refused and folded at the next wake.
HISTORY_BYTES = 5_500_000
# Room for one more wake's ten under the API's limits for one request.
HISTORY_PICTURES = 40
# The most a compaction keeps verbatim behind its note, far enough under the
# two limits above that several wakes fit before the next one.
TAIL_BYTES = 1_000_000
TAIL_PICTURES = 10
_JPEG_QUALITIES = (95, 85, 70, 55)


@dataclass(frozen=True)
class PictureLimit:
    side: int
    tokens: int


def picture_limit(model_name: object) -> PictureLimit:
    """The largest picture ``model_name`` takes without downsizing it. A model
    that is not Claude gets the high-resolution figures: its own are unknown."""
    name = model_name if isinstance(model_name, str) else ""
    version = _CLAUDE_VERSION.search(name)
    high = "claude" not in name or (
        version is not None and (int(version[1]), int(version[2] or 0)) >= (4, 7)
    )
    return PictureLimit(*(_HIGH_RESOLUTION if high else _STANDARD))


def _patches(width: int, height: int) -> int:
    return math.ceil(width / _PATCH_SIDE) * math.ceil(height / _PATCH_SIDE)


def fitted_size(width: int, height: int, limit: PictureLimit) -> tuple[int, int]:
    """``(width, height)``, or the largest size of the same shape within
    ``limit``."""
    longest = max(width, height)
    side = min(longest, limit.side)
    while True:
        size = tuple(max(1, round(edge * side / longest)) for edge in (width, height))
        if _patches(*size) <= limit.tokens:
            return size
        side -= 1


def shrunk(
    image: Image.Image, limit: PictureLimit, max_bytes: int
) -> tuple[bytes, str, tuple[int, int]]:
    """``image`` (decoded, over ``limit``) resized to it, as ``(data,
    media_type, size)``: a JPEG stays a JPEG and anything else becomes a PNG,
    unless that is over ``max_bytes``. An animation gives its first frame,
    which is all Claude sees of one."""
    jpeg = image.format in ("JPEG", "MPO")
    upright = ImageOps.exif_transpose(image)
    transparent = upright.has_transparency_data
    frame = upright.convert("RGBA" if transparent else "RGB")
    frame = frame.resize(fitted_size(*frame.size, limit), Image.Resampling.LANCZOS)
    if not jpeg:
        out = io.BytesIO()
        frame.save(out, "PNG", optimize=True)
        if out.tell() <= max_bytes:
            return out.getvalue(), "image/png", frame.size
    if transparent:
        flat = Image.new("RGB", frame.size, "white")
        flat.paste(frame, mask=frame.getchannel("A"))
        frame = flat
    for quality in _JPEG_QUALITIES:
        out = io.BytesIO()
        frame.save(out, "JPEG", quality=quality)
        if out.tell() <= max_bytes:
            break
    return out.getvalue(), "image/jpeg", frame.size


def picture_tokens(data: bytes) -> int:
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except Exception:  # noqa: BLE001 — unknown bytes are priced at the ceiling
        return _HIGH_RESOLUTION[1]
    return min(_patches(width, height), _HIGH_RESOLUTION[1])


def pictures(history: list[ModelMessage]) -> list[BinaryContent]:
    """Every binary item ``history`` would send."""
    found = []
    for message in history:
        for part in message.parts:
            content = getattr(part, "content", None)
            items = content if isinstance(content, list | tuple) else (content,)
            found.extend(item for item in items if isinstance(item, BinaryContent))
    return found
