from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from research_agent import ResearchAgent
from research_agent.checkpoint import SQLiteCheckpointStore
from research_agent.llm import DemoResearchModel
from research_agent.tools import LocalRAGTool, ResearchToolbox


def test_memory_store_shares_state_across_threads_and_isolates_instances():
    store = SQLiteCheckpointStore(":memory:")
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(store.save, "r", {"query": "跨线程"}).result()
    assert store.load("r") == {"query": "跨线程"}
    assert SQLiteCheckpointStore(":memory:").load("r") is None


def test_explicit_empty_corpus_produces_no_demo_evidence():
    assert LocalRAGTool(documents=[]).search("LangGraph") == []


def test_resume_researched_without_evidence_skips_writer(tmp_path):
    class MustNotWrite(DemoResearchModel):
        def write_report(self, query, evidence):
            pytest.fail("an empty research checkpoint must take the no-evidence route")

    store = SQLiteCheckpointStore(str(tmp_path / "checkpoint.db"))
    store.save("r", {"run_id": "r", "query": "x", "status": "researched",
                     "evidence": [], "stopped_reason": "budget_exhausted"})
    result = ResearchAgent(model=MustNotWrite(), checkpoints=store).run("x", "r", resume=True)
    assert result["status"] == "insufficient_evidence"
    assert result["stopped_reason"] == "budget_exhausted"
    assert result["evaluation"]["task_completed"] is False


def test_resume_terminal_snapshot_includes_evaluation_without_invoking_graph(tmp_path):
    store = SQLiteCheckpointStore(str(tmp_path / "checkpoint.db"))
    saved = {"run_id": "r", "query": "x", "status": "insufficient_evidence",
             "report": "资料不足", "evidence": [], "tool_calls": [], "stopped_reason": "no_evidence"}
    store.save("r", saved)
    result = ResearchAgent(checkpoints=store).run("other", "r", resume=True)
    assert result["evaluation"]["task_completed"] is False
    assert result["query"] == "x"
    assert store.load("r") == result


def test_resume_preserves_trace_and_only_counts_actual_plan_duplicates(tmp_path):
    class Planner(DemoResearchModel):
        def plan(self, query):
            return [query, query.upper(), "second"]

    class InterruptedTool(LocalRAGTool):
        def search(self, query, limit=3):
            if query == "second":
                raise KeyboardInterrupt()
            return super().search(query, limit)

    store = SQLiteCheckpointStore(str(tmp_path / "checkpoint.db"))
    interrupted = ResearchAgent(ResearchToolbox([InterruptedTool()]), Planner(), store)
    with pytest.raises(KeyboardInterrupt):
        interrupted.run("rag", "interrupted")
    agent = ResearchAgent(ResearchToolbox([LocalRAGTool()]), Planner(), store)
    resumed = agent.run("rag", "interrupted", resume=True)
    reference = agent.run("rag", "uninterrupted")
    assert [c["status"] for c in resumed["tool_calls"]] == ["success", "loop_blocked", "empty"]
    assert resumed["evaluation"] == reference["evaluation"]
    assert resumed["remaining_budget"] == reference["remaining_budget"]


def test_checkpoint_round_trip_isolated_under_concurrent_writers(tmp_path):
    store = SQLiteCheckpointStore(str(tmp_path / "runs.db"))

    def round_trip(run_id):
        state = {"run_id": run_id, "query": "带引号的 '问题'", "records": [1, 2]}
        store.save(run_id, state)
        state["records"].clear()
        return store.load(run_id)

    ids = ["a", "b", "c", "' OR 1=1 --"]
    with ThreadPoolExecutor(max_workers=4) as executor:
        states = list(executor.map(round_trip, ids))
    assert [s["run_id"] for s in states] == ids
    assert all(s["records"] == [1, 2] for s in states)
    assert store.load("unknown") is None


def test_reusing_run_id_cannot_destroy_saved_result(tmp_path):
    store = SQLiteCheckpointStore(str(tmp_path / "runs.db"))
    agent = ResearchAgent(checkpoints=store)
    original = agent.run("RAG", "fixed")
    with pytest.raises(ValueError, match="run_id"):
        agent.run("different", "fixed")
    assert store.load("fixed") == original


def test_interrupt_in_planner_leaves_a_resumable_original_query(tmp_path):
    class Crash(DemoResearchModel):
        def plan(self, query):
            raise KeyboardInterrupt()

    store = SQLiteCheckpointStore(str(tmp_path / "runs.db"))
    with pytest.raises(KeyboardInterrupt):
        ResearchAgent(model=Crash(), checkpoints=store).run("RAG", "first")
    assert store.load("first")["status"] == "started"
    result = ResearchAgent(checkpoints=store).run("ignored", "first", resume=True)
    assert result["query"] == "RAG"
    assert result["status"] == "completed"


def test_concurrent_resume_of_active_run_fails_without_running_tools(tmp_path):
    from threading import Event
    from unittest.mock import Mock

    entered = Event()
    release = Event()

    class Paused(LocalRAGTool):
        def search(self, query, limit=3):
            entered.set()
            if not release.wait(timeout=3):
                raise AssertionError("worker not released")
            return super().search(query, limit)

    db = str(tmp_path / "runs.db")
    first = ResearchAgent(ResearchToolbox([Paused()]), checkpoints=SQLiteCheckpointStore(db))
    second_tool = LocalRAGTool()
    second_tool.search = Mock(return_value=[])
    second = ResearchAgent(ResearchToolbox([second_tool]), checkpoints=SQLiteCheckpointStore(db))
    with ThreadPoolExecutor(max_workers=1) as pool:
        run = pool.submit(first.run, "RAG", "same")
        try:
            assert entered.wait(timeout=2)
            with pytest.raises(ValueError, match="run_id"):
                second.run("conflict", "same", resume=True)
            second_tool.search.assert_not_called()
        finally:
            release.set()
        result = run.result()
    assert second.run("ignored", "same", resume=True) == result


def test_checkpoint_with_conflicting_identity_cannot_redirect_writes(tmp_path):
    store = SQLiteCheckpointStore(str(tmp_path / "runs.db"))
    store.save("alias", {"run_id": "other", "query": "q", "status": "started"})
    with pytest.raises(ValueError, match="run_id"):
        ResearchAgent(checkpoints=store).run("q", "alias", resume=True)
    assert store.load("other") is None


def test_active_run_does_not_block_a_different_run_in_same_file(tmp_path):
    path = str(tmp_path / "db.sqlite")
    store = SQLiteCheckpointStore(path)
    other = ResearchAgent(ResearchToolbox([LocalRAGTool()]), checkpoints=SQLiteCheckpointStore(path))
    with store.running("one"):
        result = other.run("LangGraph", "two")
    assert result["status"] == "completed"
    assert store.load("two") == result


def test_late_writer_cannot_replace_another_process_completed_report(tmp_path):
    import subprocess
    import sys
    from threading import Event

    db = str(tmp_path / "runs.db")
    store = SQLiteCheckpointStore(db)
    entered, release = Event(), Event()

    class PausedWriter(DemoResearchModel):
        def write_report(self, query, evidence):
            entered.set()
            assert release.wait(10)
            return "迟到的报告 [1]"

    first = ResearchAgent(ResearchToolbox([LocalRAGTool()]), PausedWriter(), store)
    with ThreadPoolExecutor(max_workers=1) as pool:
        run = pool.submit(first.run, "RAG", "shared")
        try:
            assert entered.wait(3)
            # The second process resumes from the already persisted research snapshot.
            subprocess.run([sys.executable, "-c", """
import sys
from research_agent import ResearchAgent
from research_agent.checkpoint import SQLiteCheckpointStore
from research_agent.tools import ResearchToolbox
agent = ResearchAgent(ResearchToolbox([]), checkpoints=SQLiteCheckpointStore(sys.argv[1]))
agent.run('ignored', 'shared', resume=True)
""", db], check=True, timeout=8, cwd=Path(__file__).resolve().parents[1])
            committed = store.load("shared")
            assert committed["status"] == "completed"
        finally:
            release.set()
        with pytest.raises(ValueError, match="检查点"):
            run.result()
    assert store.load("shared") == committed


@pytest.mark.parametrize("interrupt_at", range(4))
def test_every_call_boundary_resumes_to_same_trace_and_budget(tmp_path, interrupt_at):
    """Replay across a failed call, unconfigured tool and normalized plan duplicate."""
    from research_agent.models import Evidence, ToolError
    from research_agent.tools import MCPResearchTool

    class Planner(DemoResearchModel):
        def plan(self, query):
            return [query, query.upper(), "other", "beyond-budget"]

    calls = []

    class Tool:
        available = True

        def __init__(self, name):
            self.name = name

        def search(self, query, limit=3):
            if len(calls) == interrupt_at and not crashed:
                raise KeyboardInterrupt()
            calls.append((self.name, query))
            if self.name == "a" and query == "q":
                raise ToolError("unavailable")
            if self.name == "b" and query == "other":
                return []
            return [Evidence("test", query, "shared", self.name)]

    def agent():
        return ResearchAgent(
            ResearchToolbox([Tool("a"), MCPResearchTool(), Tool("b")]), Planner(),
            SQLiteCheckpointStore(str(tmp_path / "trace.db")), call_budget=4,
        )

    crashed = False
    with pytest.raises(KeyboardInterrupt):
        agent().run("q", "resumed")
    crashed = True
    actual = agent().run("unused", "resumed", resume=True)
    assert calls == [("a", "q"), ("b", "q"), ("a", "other"), ("b", "other")]
    reference = agent().run("q", "reference")
    for key in ("query", "plan", "report", "evidence", "remaining_budget", "seen_calls", "evaluation"):
        assert actual[key] == reference[key]
    assert actual["stopped_reason"] == "budget_exhausted"
    assert actual["remaining_budget"] == 0

    def trace(result):
        return [{k: v for k, v in c.items() if k != "elapsed_ms"} for c in result["tool_calls"]]

    assert trace(actual) == trace(reference)
    assert [c["status"] for c in actual["tool_calls"]] == [
        "failed", "not_configured", "success", "loop_blocked", "loop_blocked",
        "loop_blocked", "success", "not_configured", "empty", "budget_exhausted",
    ]
