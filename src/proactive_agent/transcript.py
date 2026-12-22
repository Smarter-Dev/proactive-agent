"""Transcript rendering shared by the eval labeler and the proactive bot.

Stable single-letter speaker tags plus real display names, message ids,
reply markers and a [BOT] prefix for bot-authored lines.
"""

from __future__ import annotations

# The whole model-visible form of a message from a blocked user.
BLOCKED_LINE = "[BLOCKED BY USER]"
# The stamp the embedded bot led its transcript lines and notification
# headers with: ISO 8601 in UTC, ``Z`` or an offset, seconds' fractions
# optional (``2026-12-18T10:01:00Z``).
ISO_STAMP = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})"


def speaker_tags(records: list[dict]) -> dict[str, str]:
    """Stable per-author letter tags (A, B, … AA, AB) by first appearance."""
    tags: dict[str, str] = {}
    for record in records:
        if record.get("blocked"):
            continue
        author_id = record["author_id"]
        if author_id not in tags:
            tags[author_id] = _letter_tag(len(tags))
    return tags


def _letter_tag(index: int) -> str:
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


def with_attachments(record: dict, *, urls: bool = True) -> str:
    """A record's text followed by its files, so a model knows they are there.

    ``urls=False`` names the files without their links, for models that cannot
    open them. A record saved without file details says how many there were.
    The format is the bot's (smarter-dev), which writes notifications.
    """
    attachments = record.get("attachments") or ()
    parts = [f"[attachment: {_describe(a, url=urls)}]" for a in attachments]
    unlisted = record.get("attachment_count", 0) - len(attachments)
    if unlisted > 0:
        noun = "attachment" if unlisted == 1 else "attachments"
        parts.append(f"[{unlisted} {noun}, no details]")
    return " ".join(part for part in (record["content"], *parts) if part)


def _describe(attachment: dict, *, url: bool) -> str:
    details = [attachment["filename"]]
    if attachment.get("content_type"):
        details.append(attachment["content_type"])
    if attachment.get("size"):
        details.append(_format_size(attachment["size"]))
    if url and attachment["url"]:
        details.append(f"url={attachment['url']}")
    return ", ".join(details)


def _format_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def render_transcript_line(
    record: dict, tags: dict[str, str], *, attachment_urls: bool = True
) -> str:
    """The one place a channel message becomes a model-visible line.

    Both the author-id form and the blocked-user form live here, so the
    opt-out work (#74) changes them in one function.
    """
    if record.get("blocked"):
        return BLOCKED_LINE
    bot_marker = "[BOT] " if record["is_bot"] else ""
    reply_marker = (
        f" (reply to id={record['reply_to_id']})" if record["reply_to_id"] else ""
    )
    tag = tags[record["author_id"]]
    return (
        f"[id={record['id']}] {bot_marker}{tag}·{record['author_display']} "
        f"(uid={record['author_id']}){reply_marker}: "
        f"{with_attachments(record, urls=attachment_urls)}"
    )
