"""Agentic evaluation across task, tool and citation dimensions."""

from __future__ import annotations

import math
import re
from typing import Any

from .models import EXECUTED_STATUSES

CITATION = re.compile(r"\[(\d+)\]")


def strip_reference_list(text: str, evidence_count: int | None = None) -> str:
    """Only remove a trailing bibliography, never arbitrary prose after a heading."""
    lines = text.rstrip().splitlines()
    index = len(lines)
    while index and (not lines[index - 1].strip() or re.fullmatch(
        r"\s*(?:[-*]\s*)?\[\d+\]\s+.+", lines[index - 1]
    )):
        index -= 1
    if 0 < index < len(lines) and re.fullmatch(
        r"(?:#{1,6}\s*)?参考(?:来源|资料|文献)\s*[:：]?", lines[index - 1].strip()
    ):
        # A genuine list has a single label per entry. Keep ambiguous lines
        # visible to the evaluator instead of concealing out-of-range citations.
        for line in lines[index:]:
            if line.strip():
                labels = CITATION.findall(line)
                if len(labels) != 1 or (evidence_count is not None and not 1 <= int(labels[0]) <= evidence_count):
                    return text.strip()
        return "\n".join(lines[:index - 1]).strip()
    return text.strip()


def report_body(report: str, evidence_count: int | None = None) -> str:
    """Discard the question and the automatically appended bibliography."""
    lines = report.strip().splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    for index, line in enumerate(lines):
        if line.strip() == "## 参考来源":
            lines = lines[:index]
            break
    return strip_reference_list("\n".join(lines), evidence_count)


def percentile(values: list[float], pct: float) -> float:
    """Nearest rank: the first sorted sample whose cumulative share reaches pct."""
    if not values or not 0 < pct <= 100:
        raise ValueError("百分位需要非空样本及 (0, 100] 范围内的百分比")
    return sorted(values)[math.ceil(pct * len(values) / 100) - 1]


def citation_stats(body: str, evidence_count: int) -> tuple[float, list[int]]:
    """Score distinct body references without materializing every possible ID."""
    cited = {int(match) for match in CITATION.findall(body)}
    unknown = sorted(n for n in cited if not 1 <= n <= evidence_count)
    valid_count = len(cited) - len(unknown)
    coverage = valid_count / evidence_count if evidence_count else 0.0
    return coverage, unknown


def evaluate_run(state: dict[str, Any]) -> dict[str, Any]:
    evidence = state.get("evidence", [])
    tool_calls = state.get("tool_calls", [])
    body = report_body(state.get("report", ""), len(evidence))

    # Calls the harness stopped (loop, budget, unconfigured tool) never reached a tool,
    # so they count neither for nor against the tool success rate.
    executed = [call for call in tool_calls if call.get("status") in EXECUTED_STATUSES]
    answered = sum(call.get("status") in {"success", "empty"} for call in executed)
    with_results = sum(call.get("status") == "success" for call in executed)

    citation_coverage, unknown_citations = citation_stats(body, len(evidence))
    has_text = any(
        re.search(r"\w", CITATION.sub("", line)) for line in body.splitlines()
        if not line.startswith("#")
    )
    completed = state.get("status") == "completed" and has_text and citation_coverage > 0 and not unknown_citations
    return {
        "task_completed": completed,
        "tool_success_rate": round(answered / len(executed), 4) if executed else 0.0,
        "effective_result_rate": round(with_results / len(executed), 4) if executed else 0.0,
        "citation_coverage": round(citation_coverage, 4),
        "unknown_citations": unknown_citations,
        "evidence_count": len(evidence),
        "tool_call_count": len(executed),
        "harness_blocked_count": len(tool_calls) - len(executed),
        "stopped_reason": state.get("stopped_reason"),
    }
