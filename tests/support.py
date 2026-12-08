"""Settings for tests. Secrets are random, generated once per test run: none are committed."""

import secrets
from functools import cache
from typing import Any

from medlens.core.config import Settings
from medlens.core.crypto import generate_key


@cache
def secret_groups() -> dict[str, dict[str, Any]]:
    """A value for every required secret, as settings groups."""
    return {
        "database": {"password": secrets.token_urlsafe(32)},
        "s3": {"secret_access_key": secrets.token_urlsafe(32)},
        "auth": {"jwt_keys": {"test": generate_key()}, "jwt_active_key_id": "test"},
        "crypto": {
            "field_keys": {"test": generate_key()},
            "active_key_id": "test",
            "hmac_pepper": secrets.token_urlsafe(32),
        },
        # Not secrets: test defaults that keep requests fast and offline.
        "queue": {"sync_wait_seconds": 0.0},
        "verification": {"readers": "fake"},
        "embeddings": {"enabled": False},
        # Tests sign in and scan many times from one address; the limit has its own tests.
        "ratelimit": {"enabled": False},
    }


def reset_celery_clients() -> None:
    """Forget the Celery app's cached broker pools and result backend, so the next use connects
    with the current configuration. Fixtures that change broker_url or result_backend call it
    before and after, or later tests reuse clients bound to the old (or closed) connection."""
    from kombu import pools

    from medlens.queue.celery_app import celery_app

    pools.reset()  # closes and forgets every pooled connection and producer, process-wide
    celery_app._pool = None
    celery_app.amqp._producer_pool = None
    vars(celery_app._local).pop("backend", None)


def settings_groups(**groups: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``groups`` merged field by field over the generated secrets, in the test environment
    unless ``app`` says otherwise."""
    merged = {name: {**values, **groups.pop(name, {})} for name, values in secret_groups().items()}
    merged["app"] = {"environment": "test", **groups.pop("app", {})}
    # Every test app runs its lifespan: no metrics server on a fixed port unless a test asks.
    merged["observability"] = {"api_metrics_port": 0, **groups.pop("observability", {})}
    return {**merged, **groups}


def build_settings(**groups: dict[str, Any]) -> Settings:
    """Settings from explicit groups only (no .env file); see settings_groups."""
    return Settings(_env_file=None, **settings_groups(**groups))  # type: ignore[call-arg]
