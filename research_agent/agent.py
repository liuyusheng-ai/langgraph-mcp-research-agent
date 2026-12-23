"""Planner-Researcher-Writer LangGraph with a bounded tool harness."""

from __future__ import annotations

import hashlib
import logging
import threading
import traceback
import math
import time
import uuid
from collections import Counter
from concurrent.futures import Future, TimeoutError as FutureTimeout
from typing import Any, Iterator, TypedDict

from langgraph.graph import END, START, StateGraph

from .checkpoint import SQLiteCheckpointStore
from .deadline import attempt_deadline, remaining_timeout
from .evaluation import evaluate_run
from .llm import INSUFFICIENT_PREFIX, DemoResearchModel, ResearchModel
from .models import Evidence, ToolCallRecord, ToolError, TransientToolError, validate_results
from .tools import MCPResearchTool, ResearchTool, ResearchToolbox

INSUFFICIENT_REPORT = "资料不足：当前没有可核验来源，系统停止生成结论性报告。"


class ResearchState(TypedDict, total=False):
    run_id: str
    query: str
    plan: list[str]
    evidence: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    seen_calls: list[str]
    remaining_budget: int
    report: str
    status: str
    stopped_reason: str | None
    evaluation: dict[str, Any]


class ResearchAgent:
    def __init__(
        self,
        toolbox: ResearchToolbox | None = None,
        model: ResearchModel | None = None,
        checkpoints: SQLiteCheckpointStore | None = None,
        call_budget: int = 8,
        timeout_seconds: float = 5.0,
        max_retries: int = 1,
        results_per_call: int = 3,
    ) -> None:
        for name, value, minimum in (
            ("call_budget", call_budget, 0), ("max_retries", max_retries, 0),
            ("results_per_call", results_per_call, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
        if type(timeout_seconds) not in (float, int) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds 必须是有限正数")
        self.toolbox = toolbox or ResearchToolbox.default()
        self.model = model or DemoResearchModel()
        self.checkpoints = checkpoints or SQLiteCheckpointStore()
        self.call_budget = call_budget
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.results_per_call = results_per_call
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(ResearchState)
        graph.add_node("planner", self._planner)
        graph.add_node("researcher", self._researcher)
        graph.add_node("writer", self._writer)
        graph.add_node("stop_insufficient", self._stop_insufficient)
        # A resumed run re-enters at the first node it had not finished.
        graph.add_conditional_edges(
            START,
            self._route_entry,
            {"planner": "planner", "researcher": "researcher", "writer": "writer", "stop": "stop_insufficient"},
        )
        graph.add_edge("planner", "researcher")
        graph.add_conditional_edges(
            "researcher",
            self._route_after_research,
            {"writer": "writer", "stop": "stop_insufficient"},
        )
        graph.add_edge("writer", END)
        graph.add_edge("stop_insufficient", END)
        return graph.compile()

    def run(self, query: str, run_id: str | None = None, resume: bool = False) -> ResearchState:
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise ValueError("run_id 不能为空")
        if resume and not run_id:
            raise ValueError("恢复任务需要 run_id")
        actual_run_id = run_id or str(uuid.uuid4())
        with self.checkpoints.running(actual_run_id, resume=resume) as saved:
            if resume and saved is None:
                raise ValueError("未找到该 run_id 的检查点，请核对数据库和运行 ID")
            return self._run(query, actual_run_id, saved)

    def _run(self, query: str, actual_run_id: str, saved: dict[str, Any] | None) -> ResearchState:
        if saved is not None and (not isinstance(saved, dict) or saved.get("run_id") != actual_run_id):
            raise ValueError("检查点与 run_id 不匹配，已停止恢复")
        if saved is not None:
            self._validate_snapshot(saved)
        if not saved and (not isinstance(query, str) or not query.strip()):
            raise ValueError("query 不能为空")
        if saved and saved.get("status") in {"completed", "insufficient_evidence"}:
            if "evaluation" not in saved:  # Older snapshots could stop between two saves.
                saved["evaluation"] = evaluate_run(saved)
                self.checkpoints.save(actual_run_id, saved)
            return saved
        state: ResearchState = saved or {
            "run_id": actual_run_id,
            "query": query.strip(),
            "evidence": [],
            "tool_calls": [],
            "seen_calls": [],
            "remaining_budget": self.call_budget,
            "status": "started",
            "stopped_reason": None,
        }
        if saved is None:
            self.checkpoints.save(actual_run_id, state)
        return self.graph.invoke(state)

    def _validate_snapshot(self, saved: dict[str, Any]) -> None:
        def text(value: object) -> bool:
            return isinstance(value, str) and bool(value.strip())

        status = saved.get("status")
        if not text(saved.get("query")) or status not in (
            "started", "planned", "researching", "researched", "completed", "insufficient_evidence"
        ):
            raise ValueError("检查点问题或状态无效")
        if status in ("completed", "insufficient_evidence") and not text(saved.get("report")):
            raise ValueError("检查点缺少报告")
        plan = saved.get("plan", [])
        seen = saved.get("seen_calls", [])
        if (not isinstance(plan, list) or not all(map(text, plan))
                or not isinstance(seen, list) or not all(map(text, seen))):
            raise ValueError("检查点计划或去重记录无效")
        for key, fields in (("tool_calls", ("tool", "query", "status")),
                            ("evidence", ("title", "content", "source", "tool"))):
            items = saved.get(key, [])
            if not isinstance(items, list) or any(
                not isinstance(item, dict) or not all(text(item.get(k)) for k in fields) for item in items
            ):
                raise ValueError(f"检查点 {key} 格式无效")
        for call in saved.get("tool_calls", []):
            if type(call.get("result_count")) is not int or call["result_count"] < 0:
                raise ValueError("检查点工具结果数量无效")
        budget = saved.get("remaining_budget", self.call_budget)
        if type(budget) is not int or not 0 <= budget <= self.call_budget:
            raise ValueError("检查点剩余预算无效，请核对原任务的调用预算")

    def _route_entry(self, state: ResearchState) -> str:
        if state.get("status") == "researched":
            return self._route_after_research(state)
        if state.get("plan"):
            return "researcher"
        return "planner"

    def _route_after_research(self, state: ResearchState) -> str:
        return "writer" if state.get("evidence") else "stop"

    def _planner(self, state: ResearchState) -> ResearchState:
        plan = self.model.plan(state["query"])
        if not isinstance(plan, list) or any(not isinstance(q, str) or not q.strip() for q in plan):
            raise ValueError("Planner 必须返回由非空查询组成的列表")
        update: ResearchState = {"plan": plan or [state["query"]], "status": "planned"}
        self._save_partial(state, update)
        return update

    def _pending_calls(self, state: ResearchState) -> Iterator[tuple[ResearchTool, str]]:
        # Consume saved occurrences once. A later duplicate in the plan still needs
        # a loop_blocked record, but resuming itself must not create one.
        replay = Counter((call["tool"], call["query"]) for call in state.get("tool_calls", []))
        for query in state.get("plan") or [state["query"]]:
            for tool in self.toolbox.tools:
                if replay[tool.name, query]:
                    replay[tool.name, query] -= 1
                else:
                    yield tool, query

    def _researcher(self, state: ResearchState) -> ResearchState:
        with self.checkpoints.research_lock(state["run_id"]):
            return self._collect(state)

    def _collect(self, state: ResearchState) -> ResearchState:
        evidence = list(state.get("evidence", []))
        records = list(state.get("tool_calls", []))
        seen = set(state.get("seen_calls", []))
        budget = state.get("remaining_budget", self.call_budget)
        stopped_reason = state.get("stopped_reason")

        for tool, query in self._pending_calls(state):
            fingerprint = self._fingerprint(tool.name, query)
            if fingerprint in seen:
                records.append(self._blocked(tool.name, query, "loop_blocked", "重复的工具调用"))
                continue
            if not tool.available:
                seen.add(fingerprint)
                records.append(self._blocked(tool.name, query, "not_configured", "工具未配置"))
                continue
            if budget <= 0:
                stopped_reason = "budget_exhausted"
                records.append(self._blocked(tool.name, query, stopped_reason, "调用预算已用完"))
                break

            seen.add(fingerprint)
            budget -= 1
            results, record = self._execute(tool, query)
            evidence.extend(item.to_dict() for item in results)
            records.append(record.to_dict())
            self._save_partial(state, {
                "evidence": evidence,
                "tool_calls": records,
                "seen_calls": sorted(seen),
                "remaining_budget": budget,
                "status": "researching",
            })

        update: ResearchState = {
            "evidence": self._deduplicate_evidence(evidence),
            "tool_calls": records,
            "seen_calls": sorted(seen),
            "remaining_budget": budget,
            "status": "researched",
            "stopped_reason": stopped_reason,
        }
        self._save_partial(state, update)
        return update

    @staticmethod
    def _blocked(tool: str, query: str, status: str, error: str) -> dict[str, Any]:
        return ToolCallRecord(tool, query, status, result_count=0, elapsed_ms=0, error=error).to_dict()

    def _execute(self, tool: ResearchTool, query: str) -> tuple[list[Evidence], ToolCallRecord]:
        started = time.perf_counter()
        results, status, attempts, error = self._call_with_retry(tool, query)
        return results, ToolCallRecord(
            tool=tool.name,
            query=query,
            status=status,
            result_count=len(results),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            attempts=attempts,
            error=error,
        )

    def _search(self, tool: ResearchTool, query: str, deadline: float) -> list[Evidence]:
        with attempt_deadline(deadline):
            remaining_timeout()
            results = tool.search(query, self.results_per_call)
            remaining_timeout()
        return validate_results(results, self.results_per_call)

    def _start_search(self, tool: ResearchTool, query: str, deadline: float) -> Future[list[Evidence]]:
        future: Future[list[Evidence]] = Future()

        def work() -> None:
            try:
                future.set_result(self._search(tool, query, deadline))
            except BaseException as exc:
                future.set_exception(exc)

        # ThreadPoolExecutor joins even timed-out workers at interpreter exit.
        # Let the SDK finish reaping local MCP children before the CLI exits.
        threading.Thread(target=work, daemon=not isinstance(tool, MCPResearchTool)).start()
        return future

    def _call_with_retry(self, tool: ResearchTool, query: str) -> tuple[list[Evidence], str, int, str | None]:
        """Retry only transient failures (timeouts, network); a permanent error is returned at once."""
        last_status, last_error = "failed", None
        for attempt in range(1, self.max_retries + 2):
            deadline = time.monotonic() + self.timeout_seconds
            try:
                future = self._start_search(tool, query, deadline)
                results = future.result(timeout=max(0, deadline - time.monotonic()))
                return results, "success" if results else "empty", attempt, None
            except (FutureTimeout, TimeoutError):
                last_status, last_error = "timeout", f"工具调用超过 {self.timeout_seconds} 秒"
            except TransientToolError:
                last_status, last_error = "failed", "工具暂时不可用，请检查连接或限流"
            except ToolError:
                return [], "failed", attempt, "工具调用失败，请检查参数、配置或返回格式"
            except Exception as exc:  # unknown errors are treated as permanent
                # Raw exception messages can contain credentials or entire server responses.
                frames = [(f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)]
                logging.getLogger(__name__).debug("tool error %s at %s", type(exc).__name__, frames)
                return [], "failed", attempt, f"工具异常：{type(exc).__name__}"
        return [], last_status, self.max_retries + 1, last_error

    def _writer(self, state: ResearchState) -> ResearchState:
        report = self.model.write_report(state["query"], state.get("evidence", []))
        if not isinstance(report, str) or not report.strip():
            raise ValueError("Writer 返回了空报告，可从检索检查点重试")
        report = report.strip()
        update: ResearchState
        if report.startswith(INSUFFICIENT_PREFIX):
            # Real search almost always returns something; the writer decides it does not answer the question.
            update = {"report": report, "status": "insufficient_evidence", "stopped_reason": "evidence_not_relevant"}
        else:
            update = {"report": report, "status": "completed"}
        return self._finish(state, update)

    def _stop_insufficient(self, state: ResearchState) -> ResearchState:
        update: ResearchState = {
            "report": INSUFFICIENT_REPORT,
            "status": "insufficient_evidence",
            "stopped_reason": state.get("stopped_reason") or "no_evidence",
        }
        return self._finish(state, update)

    def _finish(self, state: ResearchState, update: ResearchState) -> ResearchState:
        update["evaluation"] = evaluate_run({**state, **update})
        self._save_partial(state, update)
        return update

    @staticmethod
    def _fingerprint(tool_name: str, query: str) -> str:
        normalized = " ".join(query.lower().split())
        return hashlib.sha256(f"{tool_name}:{normalized}".encode("utf-8")).hexdigest()

    @staticmethod
    def _deduplicate_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique: list[dict[str, Any]] = []
        seen_sources: set[str] = set()
        for item in evidence:
            source = item.get("source", "")
            if not source or source in seen_sources:
                continue
            seen_sources.add(source)
            unique.append(item)
        return unique

    def _save_partial(self, state: ResearchState, update: ResearchState) -> None:
        snapshot = dict(state)
        snapshot.update(update)
        self.checkpoints.save(state["run_id"], snapshot)
