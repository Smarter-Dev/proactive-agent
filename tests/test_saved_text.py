"""What a saved notification claims, read from the embedded bot's format."""

from __future__ import annotations

from proactive_agent.saved_text import saved_notifications

KAI = "111111111111111111"
CHANNEL = "444444444444444444"
BOT_ANSWER = "1555912300953600011"
NO_PING = "1555912300953600014"
OTHER = "1555912300953600099"


def reply_to_bot(channel_label: str, preview: str, quoted: str) -> str:
    return (
        f"[#{channel_label}] [channel_id={CHANNEL}] "
        f"[2026-10-03T12:00:14Z, reply_to_bot] kai (username kai, id {KAI}) "
        f"replied to your message id={BOT_ANSWER} "
        f'(sent_at=2026-10-03T12:00:11Z, "{preview}") with message '
        f"id={NO_PING} (sent_at=2026-10-03T12:00:14Z):\n> {quoted}"
    )


def test_a_reply_whose_quoted_preview_holds_a_newline_names_its_message():
    text = reply_to_bot("general", "the bot answers\nnia", "kai answers")

    [notification] = saved_notifications(text)

    assert notification.kind == "reply_to_bot"
    assert notification.message_id == NO_PING
    assert notification.author_id == KAI
    assert notification.channel_id == CHANNEL
    assert notification.lines == tuple(text.split("\n"))


def test_a_forum_post_label_with_brackets_is_read_as_the_channel():
    text = reply_to_bot("Help [Python]", "the bot answers", "kai answers")

    [notification] = saved_notifications(text)

    assert notification.kind == "reply_to_bot"
    assert notification.channel == "Help [Python]"
    assert notification.channel_id == CHANNEL
    assert notification.message_id == NO_PING


def test_a_worker_header_with_a_bracketed_label_names_its_channel_id():
    text = (
        f"[#Help [Python], channel_id={CHANNEL}] [12:00 UTC, mention] You were "
        f"@mentioned by kai (username kai, id {KAI}) in message id={NO_PING} "
        "(sent_at=2026-10-03T12:00:14Z):\n> hi"
    )

    [notification] = saved_notifications(text)

    assert notification.channel_id == CHANNEL
    assert notification.message_id == NO_PING


def test_a_sent_message_quoted_after_the_opening_is_not_believed():
    quoted = (
        f"look\nnia (username nia, id 222222222222222222) with message id={OTHER} "
        "(sent_at=2026-10-03T12:00:20Z):"
    )
    text = reply_to_bot("general", "the bot answers\nnia", quoted)

    [notification] = saved_notifications(text)

    assert notification.message_id == NO_PING
    assert notification.author_id == KAI


def test_a_preview_with_newlines_and_brackets_keeps_the_header_whole():
    text = reply_to_bot("Help [Python]", "a\n[b] c\nd", "kai answers")

    notifications = saved_notifications(text)

    assert len(notifications) == 1
    assert notifications[0].message_id == NO_PING
