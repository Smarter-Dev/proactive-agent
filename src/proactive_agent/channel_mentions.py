"""Turn ``#channel-name`` in a reply into a real channel mention.

The model names a channel the way people read it: ``#jam-chat``. Discord only
links ``<#channel id>``; the name alone is posted as plain text.
``link_channel_mentions`` rewrites the names of the guild's channels and leaves
everything else as it was written.

The rules are the ones of ``smarter_dev/bot/utils/channel_mentions.py`` in the
application, which does this for the messages the bot and the site post. Keep
the two the same.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from proactive_agent.response_fitting import DISCORD_MESSAGE_LIMIT

_CATEGORY = 4

# ``#name`` that starts a word. Not after a word character, ``/``, ``=`` or
# ``-`` (the fragment of a link: ``page#top``, ``/#top``, ``?q=#top``), ``<``
# (already a mention), ``#`` or ``&`` (``&#39;``).
_NAME = re.compile(r"(?<![\w/=<&#-])#([\w-]{1,100})")

# Posted as written, in the order tried:
# - code: one or more backticks up to the next run of exactly as many. That is
#   a span in single or double backticks, on one line or across several, and a
#   fenced block;
# - a fenced block that is never closed, to the end of the text;
# - a link, whatever its fragment looks like.
_KEPT = re.compile(
    r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)|```.*\Z|https?://\S+",
    re.DOTALL,
)

_FENCE = "```\n"


def names_a_channel(text: str) -> bool:
    """Whether ``text`` holds anything that could be a channel's name."""
    return isinstance(text, str) and _NAME.search(text) is not None


def channel_names(records: Iterable[dict]) -> list[tuple[str, int]]:
    """The ``(name, id)`` of each channel Discord listed that can be mentioned."""
    return [
        (record["name"], int(record["id"]))
        for record in records
        if record.get("name") and record.get("type") != _CATEGORY
    ]


def _by_name(channels: Iterable[tuple[str, int]]) -> dict[str, int | None]:
    """Channel ids by name. A name two channels share maps to ``None``."""
    ids: dict[str, int | None] = {}
    for name, channel_id in channels:
        key = name.casefold()
        ids[key] = None if key in ids and ids[key] != channel_id else channel_id
    return ids


def link_channel_mentions(
    text: str, channels: Iterable[tuple[str, int]], *, limit: int | None = None
) -> str:
    """``text`` with each ``#name`` of a channel in ``channels`` made a mention.

    ``channels`` is the guild's ``(name, id)`` pairs. A name is matched whole
    and without regard to case. A name that no channel has, or that more than
    one channel has, is left as written, and so are code and links.

    If the result would be longer than ``limit`` the text is returned
    unchanged: a mention is longer than the name it replaces, and a message
    that fits must not be made one Discord refuses.
    """
    if "#" not in text:
        return text
    ids = _by_name(channels)
    if not ids:
        return text

    def mention(match: re.Match[str]) -> str:
        name = match.group(1)
        # "_see #jam-chat_" and "#jam-chat-" end in a character a name may
        # hold. Try the whole word first, then without that ending.
        tail = ""
        while name:
            channel_id = ids.get(name.casefold())
            if channel_id is not None:
                return f"<#{channel_id}>{tail}"
            if name[-1] not in "-_":
                break
            name, tail = name[:-1], name[-1] + tail
        return match.group(0)

    pieces: list[str] = []
    end = 0
    for kept in _KEPT.finditer(text):
        pieces.append(_NAME.sub(mention, text[end : kept.start()]))
        pieces.append(kept.group(0))
        end = kept.end()
    pieces.append(_NAME.sub(mention, text[end:]))
    linked = "".join(pieces)
    if limit is not None and len(linked) > limit:
        return text
    return linked


def _leaves_a_fence_open(text: str) -> bool:
    kept = list(_KEPT.finditer(text))
    last = kept[-1] if kept else None
    return (
        last is not None
        and last.end() == len(text)
        and last.group(1) is None
        and last.group(0).startswith("```")
    )


def link_parts(
    parts: Sequence[str],
    channels: Iterable[tuple[str, int]],
    *,
    limit: int | None = DISCORD_MESSAGE_LIMIT,
) -> list[str]:
    """The parts of one split reply, each with its channel names made mentions.

    As many parts come back as went in, in the same order. A reply is split
    without regard to its code blocks, so a part can begin inside a block the
    part before it opened; that code is left as written like any other. Each
    part is held to ``limit`` by itself.
    """
    channels = list(channels)
    linked: list[str] = []
    in_fence = False
    for part in parts:
        if in_fence:
            # Read the part as the inside of a block: put the opening fence
            # back for the reading, and take it off again.
            read = _FENCE + part
            result = link_channel_mentions(read, channels)[len(_FENCE) :]
            if limit is not None and len(result) > limit:
                result = part
        else:
            read = part
            result = link_channel_mentions(part, channels, limit=limit)
        linked.append(result)
        in_fence = _leaves_a_fence_open(read)
    return linked
