"""Generate a single image with OpenAI's ``gpt-image-2.6-sunburst``.

The agent's ``generate_image`` tool hands a reviewed prompt here; we call the
Images API and return the raw image bytes so the engine can attach them to the
reply. We use the ``openai`` SDK directly (not pydantic-ai) because we want the
image bytes, not a text/tool-call response.

Request shape, from OpenAI's image generation guide and the model page:

- ``POST /v1/images/generations`` (``client.images.generate``); the model
  supports ``v1/images/generations`` and ``v1/images/edits`` only.
- The Images API "returns base64-encoded image data" in ``data[0].b64_json``.
- ``size`` ``1536x1024`` (landscape), ``quality`` ``medium``, ``png`` output.
- ``moderation``: "`auto` (default): Standard filtering". We leave it unset, so
  it stays ``auto``.
- A block is an HTTP 400 with ``error.code == "moderation_blocked"`` and
  ``error.type == "image_generation_user_error"``.
- Cost is tokens: image output is $30 per million tokens (about $0.036 for one
  image at these settings).
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
from collections.abc import Callable
from typing import Literal

import openai
from openai import AsyncOpenAI

from proactive_agent.credentials import require_credential

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-image-2.6-sunburst"
MODEL_ENV_VAR = "IMAGE_GENERATOR_MODEL"

# Landscape suits a diagram and a Discord embed. Quality is explicit rather
# than ``auto``, which "depends on the generated image" and so on cost.
IMAGE_SIZE = "1536x1024"
IMAGE_QUALITY = "medium"
OUTPUT_FORMAT = "png"
_FORMAT_MIME = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}

# Live latency is 23 to 27 s. One retry, because the SDK default of two with a
# long timeout holds a wake for the product of the two (and a timed-out attempt
# the server finished is still billed).
REQUEST_TIMEOUT_SECONDS = 100.0
MAX_RETRIES = 1


class ImageGenerationError(RuntimeError):
    """Raised when no usable image comes back.

    The message is safe to relay to the agent: it names the reason (a
    moderation block, a refusal, a provider failure) and never echoes the
    prompt.
    """


# Fixed neon palette every generated image must use. The dark base + cyan and
# the green/yellow/red accents are pulled straight from the site theme
# (themes/smarterdev/static/css/framework.css: --bg, --surface, --cyan, --green,
# --amber, --rose, --white/--light). Blue, orange, and magenta aren't defined as
# neons in the theme, so they're gap-filled with saturated neons chosen to sit
# alongside the cyan on the near-black background. Baking this in (rather than
# telling the model to "match the website") keeps every diagram on-brand.
PALETTE: dict[str, str] = {
    "background": "#020408",  # --bg
    "card": "#0D141E",  # elevated panel/card surface
    "text": "#D4E0EC",  # --white (primary text/labels)
    "muted_text": "#8098B0",  # --light (secondary text)
    "cyan": "#00D4FF",  # --cyan (primary accent)
    "blue": "#2B8BFF",  # neon gap-fill
    "green": "#22C55E",  # --green
    "yellow": "#EAB308",  # --amber
    "orange": "#FF8A3D",  # neon gap-fill
    "red": "#EF4444",  # --rose
    "magenta": "#FF2EC4",  # neon gap-fill
    "purple": "#8B5CF6",  # theme accent (used in charts)
}

STYLE_PREAMBLE = (
    "Render the following as a clean technical diagram on a dark background, "
    "using ONLY this fixed color palette (do not introduce any other colors):\n"
    f"- Background: {PALETTE['background']} (near-black)\n"
    f"- Panels / cards / boxes: {PALETTE['card']}\n"
    f"- Primary text and labels: {PALETTE['text']}; "
    f"secondary/muted text: {PALETTE['muted_text']}\n"
    "- Accent colors (neon, glowing on the dark background — use for strokes, "
    "shapes, arrows, and highlights):\n"
    f"    cyan {PALETTE['cyan']} (primary — prefer it), blue {PALETTE['blue']}, "
    f"green {PALETTE['green']}, yellow {PALETTE['yellow']}, "
    f"orange {PALETTE['orange']}, red {PALETTE['red']}, "
    f"magenta {PALETTE['magenta']}, purple {PALETTE['purple']}.\n"
    "Aesthetic: an engineering schematic / terminal-HUD look, cyan-forward. "
    "Build shapes from STRAIGHT LINES and RIGHT ANGLES — square-cornered boxes "
    "(never rounded corners), orthogonal connectors that bend at 90 degrees, "
    "and angular arrowheads. Avoid decorative curves, blobs, and organic "
    "shapes; only draw a curve when the concept itself is a curve (a plotted "
    "function, or a circle/arc in a geometry figure). Use thin 1-2px neon "
    "strokes with a subtle outer glow on the flat near-black background, and "
    "monospaced, slightly letter-spaced technical labels in the text color, "
    "aligned to an implicit grid with generous spacing. Keep it flat and "
    "minimal: no photorealism, no 3D or isometric extrusion, no drop shadows "
    "or gradients beyond the neon glow, no background scenery, no watermarks, "
    "and no colors outside this palette.\n"
    "IMPORTANT: never draw, print, or label any of these hex codes, color "
    "names, or these style instructions inside the image — the ONLY text in "
    "the image is the diagram's own content described below.\n\n"
    "Diagram to draw:\n"
)


ImageKind = Literal["diagram", "picture"]

# A picture gets no house style: the diagram schematic rules (square corners,
# no curves, no scenery) would ruin an illustration or a mockup.
PICTURE_PREAMBLE = ""

PREAMBLES: dict[str, str] = {"diagram": STYLE_PREAMBLE, "picture": PICTURE_PREAMBLE}


def apply_palette(prompt: str, preamble: str = STYLE_PREAMBLE) -> str:
    """Prefix a prompt with a style preamble (the brand palette by default)."""
    return f"{preamble}{prompt}"


_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=require_credential("openai-api-key"),
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
        )
    return _client


def _moderation_reason(error: openai.APIStatusError) -> str:
    """A relayable reason for a moderation block, from the error's own fields.

    Built from ``moderation_details`` (stage + coarse categories) rather than
    the provider's message, which can quote the prompt.
    """
    body = error.body if isinstance(error.body, dict) else {}
    details = body.get("moderation_details")
    details = details if isinstance(details, dict) else {}
    stage = details.get("moderation_stage")
    categories = [c for c in details.get("categories") or [] if isinstance(c, str)]
    where = {"input": "the prompt", "output": "the generated image"}.get(
        stage, "the request"
    )
    reason = f"the image provider's safety filter blocked {where}"
    if categories:
        reason += f" ({', '.join(categories)})"
    return reason


UsageSink = Callable[[str, dict[str, int]], None]


def _token_count(usage: object, name: str) -> int:
    value = getattr(usage, name, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


async def generate_image(
    prompt: str,
    *,
    kind: ImageKind = "diagram",
    usage_sink: UsageSink | None = None,
) -> tuple[bytes, str]:
    """Generate an image for ``prompt``; return ``(data, mime_type)``.

    ``kind`` picks the style text put in front of the prompt: a ``diagram``
    gets the brand schematic palette, a ``picture`` is drawn in whatever style
    the prompt asks for.

    ``usage_sink(model_id, {"input_tokens", "output_tokens", ...})`` is called
    with the usage OpenAI reports, for the ledger, as soon as a response that
    carries usage is in hand: a response that then turns out unreadable was
    still billed. A block, a provider error or a timeout reports nothing: the
    provider returns no usage for them, and a timed-out attempt the server
    went on to finish cannot be known.

    Raises :class:`ImageGenerationError` when no image comes back: a moderation
    block, a refusal, or a provider failure.
    """
    model_id = os.getenv(MODEL_ENV_VAR, DEFAULT_MODEL)
    # The prompt is written from members' messages; log its size, not its words.
    logger.info(
        "generate_image: model=%s kind=%s prompt_chars=%d", model_id, kind, len(prompt)
    )
    try:
        response = await _get_client().images.generate(
            model=model_id,
            prompt=apply_palette(prompt, PREAMBLES[kind]),
            size=IMAGE_SIZE,
            quality=IMAGE_QUALITY,
            output_format=OUTPUT_FORMAT,
            n=1,
        )
    except openai.APIStatusError as e:
        code = getattr(e, "code", None)
        logger.warning(
            "generate_image: provider error status=%s code=%s request_id=%s",
            e.status_code,
            code,
            getattr(e, "request_id", None),
        )
        if code == "moderation_blocked":
            raise ImageGenerationError(_moderation_reason(e)) from e
        if e.status_code == 400:
            raise ImageGenerationError(
                f"the image provider rejected the request ({code or 'bad request'})"
            ) from e
        raise ImageGenerationError(
            f"the image provider failed (HTTP {e.status_code})"
        ) from e
    except openai.APIError as e:  # timeouts, connection errors
        raise ImageGenerationError(
            f"the image provider could not be reached ({type(e).__name__})"
        ) from e

    # A 200 that is not JSON comes back from the SDK as a bare string, not an
    # object with ``data``.
    items = getattr(response, "data", None)
    if not isinstance(items, list | tuple):
        raise ImageGenerationError("the image provider returned an unreadable response")
    usage = getattr(response, "usage", None)
    if usage is not None:
        logger.info(
            "generate_image: usage input_tokens=%s output_tokens=%s",
            getattr(usage, "input_tokens", None),
            getattr(usage, "output_tokens", None),
        )
        if usage_sink is not None:
            tokens = {
                "input_tokens": _token_count(usage, "input_tokens"),
                "output_tokens": _token_count(usage, "output_tokens"),
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
            }
            if any(tokens.values()):
                usage_sink(model_id, tokens)
    encoded = getattr(items[0], "b64_json", None) if items else None
    if not encoded:
        raise ImageGenerationError("the image provider returned no image data")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ImageGenerationError(
            "the image provider returned unreadable image data"
        ) from e
    return data, _FORMAT_MIME[OUTPUT_FORMAT]
