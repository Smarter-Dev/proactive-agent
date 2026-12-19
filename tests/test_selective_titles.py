"""A thread's title is its author's words, never addressed to the bot: a
member who allows only addressed messages has their titles hidden, in the
channel list and in channel_details alike (smarter-dev #2)."""

from __future__ import annotations

from selective_fixture import KAI, NIA, privacy_list

from proactive_agent.runtime import (
    HIDDEN_POST_TITLE,
    channel_details_text,
    forum_post_label,
    thread_title,
)

POST = {
    "id": "820000000000000001",
    "type": 11,
    "name": "my landlord is evicting me",
    "owner_id": KAI,
    "parent_id": "820000000000000000",
}
FORUM = {"id": "820000000000000000", "type": 15, "name": "help"}


async def test_a_selective_members_thread_title_is_hidden():
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])

    assert thread_title(POST, blocked) == HIDDEN_POST_TITLE
    assert POST["name"] not in forum_post_label(POST, FORUM, blocked)
    assert POST["name"] not in channel_details_text(POST, FORUM, blocked)


async def test_a_title_written_before_the_member_widened_stays_hidden():
    """Widened after the post was made: the title stays hidden."""
    blocked, _ = await privacy_list(all_from={KAI: "2026-12-18T00:00:00Z"})

    assert thread_title(POST, blocked) == HIDDEN_POST_TITLE


async def test_a_title_by_a_member_without_rules_reads():
    blocked, _ = await privacy_list(directed_only_user_ids=[KAI])

    assert thread_title({**POST, "owner_id": NIA}, blocked) == POST["name"]
    assert POST["name"] in channel_details_text(
        {**POST, "owner_id": NIA}, FORUM, blocked
    )
