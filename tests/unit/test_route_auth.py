"""Every API route requires authentication unless it is listed below with the reason it may not,
and every route a stranger can call is rate-limited unless it is listed with the reason it is not.

A new route that forgets its auth dependency or its rate limit fails here instead of shipping.
Removing a route, or giving a listed one authentication, fails too: the lists must stay exact.
Each entry answers "what happens if a stranger calls this 10,000 times?" (decision log "Limits on
public routes").
"""

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from fastapi import FastAPI
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute

from medlens.modules.auth.deps import (
    get_current_principal,
    get_mfa_enrollee,
    get_optional_principal,
)
from medlens.ratelimit import deps as ratelimit_deps

Route = tuple[str, str]  # (method, path)

# No caller identity at all. Each entry says why that is safe.
PUBLIC: dict[Route, str] = {
    ("GET", "/.well-known/jwks.json"): "public keys for verifying our tokens",
    ("GET", "/health/live"): "orchestrator probe; constant answer",
    ("GET", "/health/ready"): "orchestrator probe; one cached probe run a second at most",
    ("POST", "/api/v1/auth/login"): "signs in; per-IP limit plus per-account lockout",
    ("POST", "/api/v1/auth/refresh"): "needs a 256-bit refresh token; per-IP limit",
    ("POST", "/api/v1/auth/email-otp/request"): "e-mails a code; per-IP and per-address limits",
    ("POST", "/api/v1/auth/email-otp/verify"): "needs the e-mailed code; five tries per code",
    ("POST", "/api/v1/auth/mfa/verify"): "needs the login's mfa_token; five tries per sign-in",
    ("POST", "/api/v1/auth/password/forgot"): "e-mails a code; per-IP and per-address limits",
    ("POST", "/api/v1/auth/password/reset"): "needs the e-mailed code; five tries per code",
    ("GET", "/api/v1/invitations/{token}"): "needs the invitation token; per-IP limit",
    ("POST", "/api/v1/invitations/{token}/accept-new"): "needs the invitation token",
    ("POST", "/api/v1/organizations/register"): "pending until verified; per-IP, per-address",
    ("POST", "/api/v1/organizations/register/verify"): "needs the e-mailed code",
    ("GET", "/api/v1/products"): "the public register; per-IP limit",
    ("GET", "/api/v1/products/{nafdac_number}"): "the public register; per-IP limit",
}

# Guests allowed (identified by X-Device-Id); signed-in callers are recognised.
GUESTS_ALLOWED: dict[Route, str] = {
    ("POST", "/api/v1/scans"): "consumers scan without an account",
    ("GET", "/api/v1/scans/{scan_id}"): "guests read their own scans by device id",
}

# Public or guest routes without a rate limit, and why a stranger calling them 10,000 times
# costs nothing that needs one.
NOT_RATE_LIMITED: dict[Route, str] = {
    ("GET", "/.well-known/jwks.json"): (
        "keys held in memory, no database or Redis call; cacheable for 5 minutes"
    ),
    ("GET", "/health/live"): (
        "constant answer, no I/O; a 429 would make the orchestrator restart a healthy instance"
    ),
    ("GET", "/health/ready"): (
        "cached instead (MEDLENS_APP__READINESS_CACHE_SECONDS): at most one probe run per "
        "second whatever the traffic; a 429 would make the orchestrator drop a healthy instance"
    ),
}

# Dependencies that reject a request without valid credentials.
REQUIRED: frozenset[Callable[..., Any]] = frozenset({get_current_principal, get_mfa_enrollee})


def api_routes(routes: Iterable[Any]) -> Iterator[APIRoute]:
    """FastAPI keeps included routers nested (decision log, "Phase 0-1 defaults")."""
    for route in routes:
        if isinstance(route, APIRoute):
            yield route
        elif hasattr(route, "original_router"):
            yield from api_routes(route.original_router.routes)
        elif hasattr(route, "routes"):
            yield from api_routes(route.routes)


def calls(dependant: Dependant) -> Iterator[Callable[..., Any]]:
    for sub in dependant.dependencies:
        if sub.call is not None:
            yield sub.call
        yield from calls(sub)


def is_rate_limit(call: Callable[..., Any]) -> bool:
    return getattr(call, "__module__", None) == ratelimit_deps.__name__ and getattr(
        call, "__name__", ""
    ).startswith("limit_")


def classify(app: FastAPI) -> dict[Route, tuple[str, bool]]:
    """Each route's (method, path) -> (authentication kind, rate-limited)."""
    found: dict[Route, tuple[str, bool]] = {}
    for route in api_routes(app.routes):
        used = set(calls(route.dependant))
        if used & REQUIRED:
            kind = "required"
        elif get_optional_principal in used:
            kind = "guests"
        else:
            kind = "public"
        limited = any(is_rate_limit(call) for call in used)
        for method in route.methods:
            found[(method, route.path)] = (kind, limited)
    return found


def test_routes_are_found(app: FastAPI) -> None:
    # Guards the walk itself: if FastAPI nests routers differently, fail instead of passing empty.
    routes = classify(app)

    assert len(routes) > 90
    assert any(limited for _, limited in routes.values())


def test_every_route_requires_authentication_unless_listed(app: FastAPI) -> None:
    routes = classify(app)

    public = {route for route, (kind, _) in routes.items() if kind == "public"}
    guests = {route for route, (kind, _) in routes.items() if kind == "guests"}

    assert public - PUBLIC.keys() == set(), "unauthenticated routes not in PUBLIC"
    assert guests - GUESTS_ALLOWED.keys() == set(), "guest routes not in GUESTS_ALLOWED"
    assert PUBLIC.keys() - public == set(), "PUBLIC lists routes that are gone or now require auth"
    assert GUESTS_ALLOWED.keys() - guests == set(), "GUESTS_ALLOWED is out of date"


def test_every_route_a_stranger_can_call_is_rate_limited_unless_listed(app: FastAPI) -> None:
    routes = classify(app)
    open_routes = {route for route, (kind, _) in routes.items() if kind != "required"}
    unlimited = {route for route in open_routes if not routes[route][1]}

    assert unlimited - NOT_RATE_LIMITED.keys() == set(), "open routes without a rate limit"
    assert NOT_RATE_LIMITED.keys() - unlimited == set(), "NOT_RATE_LIMITED is out of date"


def test_metrics_are_not_an_app_route(app: FastAPI) -> None:
    assert not any(path == "/metrics" for _, path in classify(app))
