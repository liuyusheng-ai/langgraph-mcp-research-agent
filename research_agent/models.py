"""Shared data structures for tools, checkpoints and evaluation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


class ToolError(Exception):
    """A tool failed in a way that retrying will not fix (bad arguments, server error)."""


class TransientToolError(ToolError):
    """A tool failed in a way that may succeed on retry (network, timeout)."""


# Executed calls reached a tool; the harness statuses were stopped before any call was made.
EXECUTED_STATUSES = {"success", "empty", "failed", "timeout"}
HARNESS_STATUSES = {"loop_blocked", "budget_exhausted", "not_configured"}


@dataclass(frozen=True)
class Evidence:
    title: str
    content: str
    source: str
    tool: str
    score: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_results(results: list[Evidence], limit: int) -> list[Evidence]:
    """Enforce the same tool contract before caching or passing evidence to a writer."""
    if not isinstance(results, list):
        raise ToolError("工具必须返回 Evidence 列表")
    for item in results:
        if not isinstance(item, Evidence) or not all(
            isinstance(field, str) and field.strip()
            for field in (item.title, item.content, item.source, item.tool)
        ):
            raise ToolError("证据缺少标题、正文、来源或工具名")
        if type(item.score) not in (int, float) or not math.isfinite(item.score):
            raise ToolError("证据分数必须为有限数值")
    return results[:limit]


@dataclass(frozen=True)
class ToolCallRecord:
    tool: str
    query: str
    status: str
    result_count: int
    elapsed_ms: int
    attempts: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
