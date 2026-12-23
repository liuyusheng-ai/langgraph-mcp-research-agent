import sys
from unittest.mock import Mock

import pytest

import cli
from eval.run_eval import run_research_tasks
from research_agent import ResearchAgent
from research_agent.checkpoint import SQLiteCheckpointStore
from research_agent.tools import WebSearchTool


def test_explicit_offline_search_overrides_ambient_key(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "dummy")
    post = Mock(side_effect=AssertionError("unexpected request"))
    monkeypatch.setattr("requests.post", post)
    assert WebSearchTool(api_key="").search("Agent")[0].source.startswith("demo://")
    post.assert_not_called()


def test_offline_evaluation_never_uses_ambient_key(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "dummy")
    post = Mock(side_effect=AssertionError("unexpected request"))
    monkeypatch.setattr("requests.post", post)
    rows = run_research_tasks([{"id": "test", "query": "Agent", "answerable": True, "min_evidence": 1}], tmp_path)
    post.assert_not_called()
    assert rows[0]["passed"]


def test_demo_server_location_is_independent_of_current_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["cli.py", "MCP 权限", "--demo-mcp", "--run-id", "case"])
    cli.main()
    result = SQLiteCheckpointStore().load("case")
    assert any(e["source"].startswith("mcp-demo://") for e in result["evidence"])


def test_cli_resume_requires_id_before_creating_database(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["cli.py", "test", "--resume"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--run-id" in capsys.readouterr().err
    assert not (tmp_path / "research_checkpoints.db").exists()


def test_resume_unknown_id_does_not_start_a_new_run(tmp_path):
    store = SQLiteCheckpointStore(str(tmp_path / "runs.db"))
    with pytest.raises(ValueError, match="run_id"):
        ResearchAgent(checkpoints=store).run("test", run_id="no-such-run", resume=True)
    assert store.load("no-such-run") is None


def test_damaged_completed_trace_gives_cli_error_without_traceback(tmp_path, monkeypatch, capsys):
    db = str(tmp_path / "cli.db")
    store = SQLiteCheckpointStore(db)
    store.save("r", {"run_id": "r", "query": "q", "status": "completed", "report": "结论 [1]",
                     "tool_calls": [{"tool": "t", "query": "q", "status": "success"}]})
    monkeypatch.setattr(sys, "argv", ["cli.py", "q", "--run-id", "r", "--resume", "--checkpoint-db", db])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "检查点" in captured.err
    assert "Traceback" not in captured.err and not captured.out
