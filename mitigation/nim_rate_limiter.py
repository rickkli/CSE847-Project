# Modified by Cursor: NIM request pacing for mitigation benchmark and judge cache.

from __future__ import annotations

import time

from config import BATCH_COOLDOWN_SEC, REQUESTS_PER_BATCH


class NimRateLimiter:
    """Pause after every REQUESTS_PER_BATCH API calls to stay below 40 requests/minute."""

    def __init__(self) -> None:
        self._requests_in_batch = 0

    def after_request(self) -> None:
        self._requests_in_batch += 1
        if self._requests_in_batch < REQUESTS_PER_BATCH:
            return
        print(
            f"Rate limit: {REQUESTS_PER_BATCH} NIM calls in this window; "
            f"sleeping {BATCH_COOLDOWN_SEC:.0f}s..."
        )
        time.sleep(BATCH_COOLDOWN_SEC)
        self._requests_in_batch = 0