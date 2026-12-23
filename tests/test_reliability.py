from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from research_agent import ResearchAgent
from research_agent.checkpoint import SQLiteCheckpointStore
from research_agent.mcp_client import MCPClient, MCPServerConfig
from research_agent.models import Evidence, TransientToolError
from research_agent.tools import MetaSearchTool, ResearchToolbox, WebSearchTool


def agent(*tools, **kwargs):
    return ResearchAgent(ResearchToolbox(list(tools)), checkpoints=SQLiteCheckpointStore(":memory:"), **kwargs)


@pytest.mark.parametrize("field,value", [
    ("max_retries", -1), ("call_budget", -1), ("call_budget", 2.5), ("results_per_call", 0),
    ("timeout_seconds", float("nan")), ("timeout_seconds", float("inf")), ("timeout_seconds", 0),
])
def test_invalid_limits_rejected_before_any_calls(field, value):
    with pytest.raises(ValueError, match=field):
        agent(**{field: value})


def test_blank_query_cannot_trigger_search():
    search = Mock(return_value=[])
    with pytest.raises(ValueError, match="query"):
        agent(SimpleNamespace(name="test", available=True, search=search)).run(" \t ")
    search.assert_not_called()


@pytest.mark.parametrize("bad", [None, ["text"], [Evidence("t", "  ", "source", "tool")],
                                 [Evidence("t", "body", " ", "tool")]])
def test_invalid_response_is_a_permanent_failure_and_next_tool_runs(bad):
    broken = SimpleNamespace(name="broken", available=True, search=Mock(return_value=bad))
    valid = SimpleNamespace(name="ok", available=True, search=Mock(return_value=[Evidence("t", "ok", "s", "ok")]))
    result = agent(broken, valid).run("question")
    assert [c["status"] for c in result["tool_calls"]] == ["failed", "success"]
    assert broken.search.call_count == 1
    assert [e["source"] for e in result["evidence"]] == ["s"]


def test_tavily_native_timeout_fits_attempt(monkeypatch):
    post = Mock(return_value=SimpleNamespace(status_code=200, json=lambda: {"results": []}))
    monkeypatch.setattr("requests.post", post)
    agent(WebSearchTool("dummy"), timeout_seconds=1.5).run("q")
    assert 0 < post.call_args.kwargs["timeout"] <= 1.5


def test_meta_does_not_start_backoff_or_next_round_past_deadline(monkeypatch):
    ddgs = Mock()
    ddgs.return_value.text.return_value = []
    monkeypatch.setitem(sys.modules, "ddgs", SimpleNamespace(DDGS=ddgs))
    monkeypatch.setitem(sys.modules, "ddgs.exceptions", SimpleNamespace(
        DDGSException=RuntimeError, RatelimitException=ConnectionError, TimeoutException=TimeoutError,
    ))
    # Use a spy instead of delaying the worker, so the old implementation fails immediately.
    sleep = Mock()
    monkeypatch.setattr("time.sleep", sleep)
    tool = MetaSearchTool(backends=("bing",), rounds=3, backoff_seconds=10)
    result = agent(tool, timeout_seconds=1.5, max_retries=0).run("q")
    assert ddgs.call_count == 1
    assert 0 < ddgs.call_args.kwargs["timeout"] <= 1.5
    sleep.assert_not_called()
    assert result["tool_calls"][0]["status"] == "timeout"


@pytest.mark.parametrize("method", ["list_tools", "call_tool"])
def test_async_mcp_timeout_covers_discovery_and_closes_session(monkeypatch, method):
    closed = []

    async def slow():
        await asyncio.sleep(0.1)
        return SimpleNamespace(tools=[])

    @asynccontextmanager
    async def session():
        try:
            yield SimpleNamespace(list_tools=slow)
        finally:
            closed.append(True)

    client = MCPClient(MCPServerConfig(command="unused", timeout_seconds=0.01))
    monkeypatch.setattr(client, "_session", session)
    with pytest.raises(TransientToolError, match="超"):
        asyncio.run(client.list_tools() if method == "list_tools" else client.call_tool("x", {}))
    assert closed == [True]


@pytest.mark.parametrize("code,expected", [(400, 1), (401, 1), (429, 2), (503, 2)])
def test_tavily_retry_decision_is_based_on_http_status(code, expected, monkeypatch):
    post = Mock(side_effect=[
        SimpleNamespace(status_code=code),
        SimpleNamespace(status_code=200, json=lambda: {"results": [{"url": "https://example.org", "content": "x"}]}),
    ])
    monkeypatch.setattr("requests.post", post)
    result = agent(WebSearchTool("dummy"), call_budget=1).run("question")
    call = result["tool_calls"][0]
    assert post.call_count == call["attempts"] == expected
    assert call["status"] == ("success" if expected == 2 else "failed")
    assert result["remaining_budget"] == 0
    assert result["evaluation"]["tool_call_count"] == 1


def test_partial_failure_does_not_hide_good_evidence_or_spend_more_than_budget():
    failed = SimpleNamespace(name="bad", available=True, search=Mock(side_effect=ConnectionError("broken")))
    good = SimpleNamespace(name="ok", available=True, search=Mock(return_value=[Evidence("t", "c", "s", "ok")]))
    blocked = SimpleNamespace(name="late", available=True, search=Mock())
    result = agent(failed, good, blocked, call_budget=2).run("question")
    blocked.search.assert_not_called()
    assert result["evaluation"]["task_completed"] is True
    assert result["evaluation"]["tool_success_rate"] == 0.5
    assert result["stopped_reason"] == "budget_exhausted"
    assert result["evaluation"]["harness_blocked_count"] == 1


@pytest.mark.parametrize("evidence", [
    Evidence(None, "content", "source", "tool"),
    Evidence("title", "content", "source", "tool", score=float("nan")),
    Evidence("title", "content", "source", "tool", score=float("inf")),
])
def test_non_serializable_or_invalid_evidence_does_not_reach_writer(evidence):
    custom = SimpleNamespace(name="custom", available=True, search=Mock(return_value=[evidence]))
    result = agent(custom).run("q")
    assert result["status"] == "insufficient_evidence"
    assert result["tool_calls"][0]["status"] == "failed"
    assert not result["evidence"]
