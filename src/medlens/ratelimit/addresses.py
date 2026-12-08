"""Codes e-mailed to one address, whoever asks and from wherever.

Per-IP limits do not stop a caller with many addresses (or patience) from sending one person
thousands of e-mails. Every flow that e-mails a code (consumer sign-in, password reset,
organization registration, adding an address) checks this before anything else, for every
address alike, so the answer never depends on whether the address has an account: at most one
code per MEDLENS_RATELIMIT__EMAIL_CODE_COOLDOWN_SECONDS and MEDLENS_RATELIMIT__EMAIL_CODES_PER_HOUR
per hour. Fails closed (503) without Redis, like sign-in: the codes live in Redis anyway.
Addresses are kept only as keyed hashes.
"""

from medlens.core.config import RateLimitSettings
from medlens.core.crypto import keyed_digest
from medlens.core.errors import RateLimited
from medlens.ratelimit.limiter import SlidingWindowLimiter

COOLDOWN_BUCKET = "email_code_cooldown"
HOURLY_BUCKET = "email_codes_hourly"


class EmailCodeLimit:
    def __init__(self, limiter: SlidingWindowLimiter, settings: RateLimitSettings) -> None:
        self._limiter = limiter
        self._settings = settings

    async def check(self, email: str) -> None:
        """Records a code request for ``email``; RateLimited (429) when it is over a limit."""
        settings = self._settings
        if not settings.enabled:
            return
        subject = keyed_digest(email.strip().lower(), purpose="ratelimit_email")
        # The cooldown first: requests it refuses then do not use up the hourly allowance.
        for bucket, limit, window in (
            (COOLDOWN_BUCKET, 1, settings.email_code_cooldown_seconds),
            (HOURLY_BUCKET, settings.email_codes_per_hour, 3600),
        ):
            retry = await self._limiter.retry_after(
                bucket, subject, limit=limit, window_seconds=window, fail_open=False
            )
            if retry is not None:
                raise RateLimited(
                    "A code was sent to this address recently. Check the inbox, or try again "
                    "later.",
                    retry_after_seconds=retry,
                )
