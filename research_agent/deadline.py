"""Cooperative timeout for nested search calls, including cache wrappers."""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_deadline: ContextVar[float | None] = ContextVar("tool_deadline", default=None)


@contextmanager
def attempt_deadline(deadline: float) -> Iterator[None]:
    token = _deadline.set(deadline)
    try:
        yield
    finally:
        _deadline.reset(token)


def remaining_timeout(limit: float = float("inf")) -> float:
    """Clamp a native timeout to the current attempt, failing before any late I/O."""
    deadline = _deadline.get()
    if deadline is None:
        return limit
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("工具调用已超时")
    return min(limit, remaining)
