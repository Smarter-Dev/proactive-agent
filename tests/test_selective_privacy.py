"""Members who allow only messages addressed to the bot (smarter-dev #2/#4).

A member on ``directed_only_user_ids`` keeps two kinds of message visible: a
real Discord mention of the bot's own id, and a direct reply to a message the
bot wrote (ping on or off). Everything else they write is hidden. A member who
switched back to all messages keeps ordinary messages from before ``all_from``
hidden. Full blocks and ``read_from`` override every exception.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import fakeredis.aioredis
import httpx
from purge_fakes import FakeAPI

from proactive_agent.api import ApplicationAPI
from proactive_agent.blocked_users import BlockedUsers, first_snowflake
from proactive_agent.contracts import BlockedUsersList

SELECTIVE = "300000000000000001"
WIDENED = "300000000000000002"
FULL = "300000000000000003"
OPTED_IN = "300000000000000004"
EVERYONE = "300000000000000005"
SWITCHED_AT = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
BEFORE_SWITCH = str(first_snowflake(SWITCHED_AT - timedelta(hours=1)) + 1)
AFTER_SWITCH = str(first_snowflake(SWITCHED_AT + timedelta(hours=1)) + 1)


class ListAPI(FakeAPI):
    async def get_blocked_users(self):
        return BlockedUsersList.model_validate(await super().get_blocked_users())


async def selective_list(**listing) -> BlockedUsers:
    api = ListAPI()
    api.blocked = {"revision": 7, "user_ids": [], **listing}
    blocked = BlockedUsers(api, fakeredis.aioredis.FakeRedis())
    assert await blocked.refresh()
    return blocked


def test_the_list_reads_the_selective_fields():
    listing = BlockedUsersList.model_validate(
        {
            "revision": 2,
            "user_ids": [FULL],
            "read_from": {},
            "directed_only_user_ids": [SELECTIVE],
            "all_from": {WIDENED: SWITCHED_AT.isoformat()},
        }
    )

    assert listing.directed_only_user_ids == [SELECTIVE]
    assert listing.all_from == {WIDENED: SWITCHED_AT}


def test_an_older_server_without_the_selective_fields_selects_nobody():
    listing = BlockedUsersList.model_validate({"revision": 2, "user_ids": []})

    assert listing.directed_only_user_ids == []
    assert listing.all_from == {}


def test_a_selective_id_that_is_not_a_snowflake_is_refused():
    try:
        BlockedUsersList.model_validate(
            {"revision": 2, "user_ids": [], "directed_only_user_ids": ["kai"]}
        )
    except ValueError:
        return
    raise AssertionError("expected a validation error")


async def test_the_client_asks_for_the_second_visibility_version():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "revision": 4,
                "user_ids": [],
                "directed_only_user_ids": [SELECTIVE],
            },
        )

    api = ApplicationAPI(
        base_url="https://smarter.dev/api",
        api_key="key",
        transport=httpx.MockTransport(handler),
    )
    listing = await api.get_blocked_users()
    await api.close()

    assert requests[0].url.path == "/api/privacy/blocked-users"
    assert requests[0].url.params["visibility_version"] == "2"
    assert listing.directed_only_user_ids == [SELECTIVE]


async def test_a_selective_member_keeps_only_messages_addressed_to_the_bot():
    blocked = await selective_list(directed_only_user_ids=[SELECTIVE])

    assert blocked.hides_message(SELECTIVE, AFTER_SWITCH, addressed=False)
    assert not blocked.hides_message(SELECTIVE, AFTER_SWITCH, addressed=True)
    assert not blocked.is_blocked(SELECTIVE, AFTER_SWITCH)
    assert blocked.has_selective_rules
    assert SELECTIVE in blocked.selective_user_ids


async def test_everyone_else_reads_normally():
    blocked = await selective_list(directed_only_user_ids=[SELECTIVE])

    assert not blocked.hides_message(EVERYONE, AFTER_SWITCH, addressed=False)
    assert EVERYONE not in blocked.selective_user_ids
    assert not blocked.hides_message(None, AFTER_SWITCH, addressed=False)


async def test_a_full_block_overrides_an_addressed_message():
    blocked = await selective_list(
        user_ids=[FULL], directed_only_user_ids=[FULL, SELECTIVE]
    )

    assert blocked.hides_message(FULL, AFTER_SWITCH, addressed=True)


async def test_a_prior_opt_out_overrides_an_addressed_message():
    blocked = await selective_list(
        read_from={OPTED_IN: SWITCHED_AT.isoformat()},
        directed_only_user_ids=[OPTED_IN],
    )

    assert blocked.hides_message(OPTED_IN, BEFORE_SWITCH, addressed=True)
    assert not blocked.hides_message(OPTED_IN, AFTER_SWITCH, addressed=True)


async def test_an_addressed_message_without_an_id_after_a_prior_opt_out_is_hidden():
    """The addressed fact cannot show the message came after the opt-in."""
    blocked = await selective_list(read_from={OPTED_IN: SWITCHED_AT.isoformat()})

    assert blocked.hides_message(OPTED_IN, None, addressed=True)
    assert blocked.hides_message(OPTED_IN, None, addressed=False)
    assert not blocked.hides_message(EVERYONE, None, addressed=False)
    # Author-only checks (a name in a notification body) keep their meaning.
    assert not blocked.is_blocked(OPTED_IN)


async def test_widening_to_all_messages_keeps_older_ordinary_messages_hidden():
    blocked = await selective_list(all_from={WIDENED: SWITCHED_AT.isoformat()})

    assert blocked.hides_message(WIDENED, BEFORE_SWITCH, addressed=False)
    assert not blocked.hides_message(WIDENED, BEFORE_SWITCH, addressed=True)
    assert not blocked.hides_message(WIDENED, AFTER_SWITCH, addressed=False)
    assert WIDENED in blocked.selective_user_ids
    assert blocked.has_selective_rules


async def test_an_unreadable_message_id_from_a_selective_member_is_hidden():
    blocked = await selective_list(all_from={WIDENED: SWITCHED_AT.isoformat()})

    assert blocked.hides_message(WIDENED, "not-a-snowflake", addressed=False)


async def test_a_list_without_selective_rules_reports_none():
    blocked = await selective_list(user_ids=[FULL])

    assert not blocked.has_selective_rules
    assert blocked.selective_user_ids == frozenset()


async def test_any_rule_counts_as_a_restriction():
    assert not (await selective_list()).has_restrictions
    assert (await selective_list(user_ids=[FULL])).has_restrictions
    assert (
        await selective_list(read_from={OPTED_IN: SWITCHED_AT.isoformat()})
    ).has_restrictions
    assert (await selective_list(directed_only_user_ids=[SELECTIVE])).has_restrictions
    assert (
        await selective_list(all_from={WIDENED: SWITCHED_AT.isoformat()})
    ).has_restrictions


async def test_every_member_with_a_rule_is_restricted():
    blocked = await selective_list(
        user_ids=[FULL],
        read_from={OPTED_IN: SWITCHED_AT.isoformat()},
        directed_only_user_ids=[SELECTIVE],
        all_from={WIDENED: SWITCHED_AT.isoformat()},
    )

    assert blocked.restricted_user_ids == {FULL, OPTED_IN, SELECTIVE, WIDENED}
    assert (await selective_list()).restricted_user_ids == frozenset()
