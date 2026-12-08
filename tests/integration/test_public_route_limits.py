"""Limits on the routes a stranger can call (decision log "Limits on public routes"): token
refresh, product lookups and scan polling per client IP; codes e-mailed to one address per
address, whoever asks, the same for addresses with and without an account."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from medlens.core.config import Settings
from medlens.modules.organizations.models import Organization
from tests.integration.api_support import Api, open_api
from tests.integration.support import make_settings
from tests.integration.test_auth_email import address, registration

pytestmark = pytest.mark.integration

ROUTE_LIMITS = {
    "enabled": True,
    "logins_per_minute": 100,  # out of the way: these tests are about the other limits
    "refresh_per_minute": 2,
    "public_reads_per_minute": 2,
    "scan_reads_per_minute": 2,
    "email_code_cooldown_seconds": 60,
    "email_codes_per_hour": 5,
}


async def api_with(
    limits: dict[str, Any], database_groups: dict[str, Any], redis_groups: dict[str, Any]
) -> Any:
    settings = make_settings(
        database=database_groups, redis=redis_groups, ratelimit={**ROUTE_LIMITS, **limits}
    )
    return open_api(settings)


@pytest.fixture
async def limited(
    migrated_settings: Settings, database_groups: dict[str, Any], redis_groups: dict[str, Any]
) -> AsyncIterator[Api]:
    async with await api_with({}, database_groups, redis_groups) as api:
        yield api


def assert_limited(response: Any, *, at_most: int) -> None:
    assert response.status_code == 429, response.text
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["type"] == "urn:medlens:problem:rate-limited"
    assert 1 <= int(response.headers["retry-after"]) <= at_most


# ------------------------------------------------------------------------- per client IP
async def test_token_refresh_is_limited(limited: Api) -> None:
    responses = [
        await limited.client.post("/api/v1/auth/refresh", json={"refresh_token": "x" * 43})
        for _ in range(3)
    ]

    assert [response.status_code for response in responses[:2]] == [401, 401]
    assert_limited(responses[2], at_most=60)


async def test_product_lookups_and_searches_share_a_limit(limited: Api) -> None:
    lookup = await limited.client.get("/api/v1/products/A4-0000")
    search = await limited.client.get("/api/v1/products", params={"query": "paracetamol"})
    refused = await limited.client.get("/api/v1/products/A4-0000")

    assert (lookup.status_code, search.status_code) == (404, 200)
    assert_limited(refused, at_most=60)


async def test_scan_polling_is_limited(limited: Api) -> None:
    headers = {"X-Device-Id": f"device-{uuid4().hex}"}
    url = f"/api/v1/scans/{uuid4()}"

    responses = [await limited.client.get(url, headers=headers) for _ in range(3)]

    assert [response.status_code for response in responses[:2]] == [404, 404]
    assert_limited(responses[2], at_most=60)


# ------------------------------------------------------------------------- per address
async def test_one_code_per_address_per_cooldown_whoever_asks(limited: Api) -> None:
    email = address()

    first = await limited.client.post("/api/v1/auth/email-otp/request", json={"email": email})
    # Another flow, same address: the limit belongs to the address, not the route.
    again = await limited.client.post("/api/v1/auth/password/forgot", json={"email": email})
    other = await limited.client.post("/api/v1/auth/email-otp/request", json={"email": address()})

    assert first.status_code == 202
    assert_limited(again, at_most=60)
    assert other.status_code == 202
    assert len(limited.emails_to(email)) == 1


async def test_the_answer_does_not_reveal_whether_an_address_has_an_account(
    limited: Api,
) -> None:
    known = await limited.create_user(email=address())
    unknown = address()
    assert known.email is not None

    answers = {}
    for email in (known.email, unknown):
        first = await limited.client.post("/api/v1/auth/password/forgot", json={"email": email})
        second = await limited.client.post("/api/v1/auth/password/forgot", json={"email": email})
        answers[email] = (first.status_code, second.status_code)

    assert answers[known.email] == answers[unknown] == (202, 429)


async def test_codes_per_address_per_hour(
    migrated_settings: Settings, database_groups: dict[str, Any], redis_groups: dict[str, Any]
) -> None:
    limits = {"email_code_cooldown_seconds": 1, "email_codes_per_hour": 2}
    email = address()
    async with await api_with(limits, database_groups, redis_groups) as api:
        statuses = []
        for _ in range(3):
            response = await api.client.post(
                "/api/v1/auth/email-otp/request", json={"email": email}
            )
            statuses.append(response.status_code)
            await asyncio.sleep(1.05)  # past the cooldown

    assert statuses == [202, 202, 429]
    assert int(response.headers["retry-after"]) > 1  # the hourly window, not the cooldown


async def test_registration_is_limited_per_address_before_anything_is_written(
    limited: Api,
) -> None:
    email = address()
    forms = [registration(email), registration(email)]

    first = await limited.client.post("/api/v1/organizations/register", json=forms[0])
    second = await limited.client.post("/api/v1/organizations/register", json=forms[1])
    with limited.sync_sessions() as session:
        created = session.scalar(
            select(func.count())
            .select_from(Organization)
            .where(
                Organization.registration_number.in_(
                    [form["organization"]["registration_number"] for form in forms]
                )
            )
        )

    assert first.status_code == 202, first.text
    assert_limited(second, at_most=60)
    assert created == 1
