"""Failure accounting for one loaded model on its worker's event loop."""

from math import ceil
from typing import Literal


class CircuitOpen(Exception):
    def __init__(self, remaining: float):
        self.retry_after = max(1, ceil(remaining))


class ExecutionTimeout(TimeoutError):
    """The model's execution budget expired independently of any caller."""


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown: float):
        self.threshold = threshold
        self.cooldown = cooldown
        self.state: Literal["closed", "open", "half_open"] = "closed"
        self.failures = 0
        self.retry_at = 0.0

    def available(self, now: float) -> bool:
        return self.state == "closed" or (self.state == "open" and now >= self.retry_at)

    def start(self, now: float) -> None:
        if not self.available(now):
            raise CircuitOpen(self.retry_at - now)
        if self.state == "open":
            self.state = "half_open"

    def succeed(self) -> None:
        self.state = "closed"
        self.failures = 0

    def fail(self, now: float) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.threshold:
            self.state = "open"
            self.retry_at = now + self.cooldown
