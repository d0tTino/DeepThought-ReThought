"""Bounded, process-local HTTP inference recovery for the remote responder."""
from __future__ import annotations

import asyncio
import math
import time

import aiohttp


class ModelUnavailable(RuntimeError):
    def __init__(self, delay: float = 1.0, *, permanent: bool = False):
        super().__init__("Model backend unavailable")
        self.delay = delay
        self.permanent = permanent


class ResilientBackend:
    """Never retries inside an HTTP request. One probe after a short cooldown."""
    def __init__(self, backend, *, clock=time.monotonic, timeout=12.0, cooldown=2.0):
        self.backend = backend
        self.clock = clock
        self.timeout = timeout
        self.cooldown = cooldown
        self.failures = 0
        self.open_until = 0.0
        self.probing = False

    async def generate_candidates(self, prompt: str, count: int):
        now = self.clock()
        if now < self.open_until or self.probing:
            raise ModelUnavailable(max(1.0, self.open_until-now))
        # The normal subscription serializes calls; this also excludes
        # concurrent probes after a circuit opens.
        probe = self.failures >= 2
        if probe:
            self.probing = True
        try:
            result = await asyncio.wait_for(
                self.backend.generate_candidates(prompt, count), timeout=self.timeout)
            if not isinstance(result, list) or not any(
                isinstance(item, dict) and isinstance(item.get("text"), str)
                and item["text"].strip() for item in result
            ):
                raise ValueError("No valid model candidate")
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            # Bad credentials/configuration should not be retried per turn.
            permanent = isinstance(exc, aiohttp.ClientResponseError) and (
                400 <= exc.status < 500 and exc.status not in (408, 429))
            self.failures = min(self.failures+1, 2)
            if self.failures >= 2:
                self.open_until = self.clock()+self.cooldown
            raise ModelUnavailable(self.cooldown if self.failures >= 2 else 1.0,
                                   permanent=permanent) from None
        else:
            self.failures = 0
            self.open_until = 0.0
            return result
        finally:
            if probe:
                self.probing = False

    async def close(self):
        await self.backend.close()


def retry_delay(msg, error: ModelUnavailable) -> float | None:
    """Use broker delivery count; do not guess retry state when unavailable."""
    try:
        attempt = msg.metadata.num_delivered
    except Exception:
        return None
    if error.permanent or type(attempt) is not int or not 1 <= attempt < 3:
        return None
    return min(10.0, max(error.delay, float(2 ** (attempt-1))))
