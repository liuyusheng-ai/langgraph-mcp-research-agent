import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from research_agent.mcp_client import MCPClient, MCPServerConfig
from research_agent.models import ToolError, TransientToolError
from research_agent.tools import MCPResearchTool, WebSearchTool


def session_client(monkeypatch, session):
    @asynccontextmanager
    async def connect():
        yield session

    client = MCPClient(MCPServerConfig("unused", timeout_seconds=1))
    monkeypatch.setattr(client, "_session", connect)
    return client


def page(name, cursor=None):
    return SimpleNamespace(tools=[SimpleNamespace(name=name)], nextCursor=cursor)


def test_tool_discovery_and_execution_follow_pagination(monkeypatch):
    async def listing(cursor=None):
        if cursor is None:
            return page("unrelated", "2")
        assert cursor == "2"
        return page("search")

    call = AsyncMock(return_value=SimpleNamespace(isError=False, content=[SimpleNamespace(type="text", text="ok")]))
    client = session_client(monkeypatch, SimpleNamespace(list_tools=listing, call_tool=call))
    assert asyncio.run(client.list_tools()) == ["unrelated", "search"]
    assert client.call_tool_sync("search", {"query": "q"}) == ["ok"]
    call.assert_awaited_once_with("search", {"query": "q"})


def test_discovery_fails_cleanly_on_repeated_cursor(monkeypatch):
    listing = AsyncMock(return_value=page("t", "same"))
    client = session_client(monkeypatch, SimpleNamespace(list_tools=listing))
    with pytest.raises(ToolError, match="分页"):
        asyncio.run(client.list_tools())
    assert listing.await_count == 2


def test_mcp_non_text_blocks_do_not_become_evidence(monkeypatch):
    blocks = [SimpleNamespace(type="image", data="opaque"), SimpleNamespace(type="text", text="正文")]
    session = SimpleNamespace(list_tools=AsyncMock(return_value=page("search")),
                              call_tool=AsyncMock(return_value=SimpleNamespace(isError=False, content=blocks)))
    client = session_client(monkeypatch, session)
    assert client.call_tool_sync("search", {}) == ["正文"]


def test_mcp_invalid_values_do_not_consume_result_slots():
    contents = ['[null, "  ", {}, {"content": []}, {"content": " "}]', ' {"content": "  有效  ", "source": " s "} ']
    tool = MCPResearchTool(client=SimpleNamespace(call_tool_sync=Mock(return_value=contents)))
    results = tool.search("q", limit=1)
    assert [(e.content, e.source) for e in results] == [("有效", "s")]


def test_mcp_only_empty_or_non_text_results_are_empty():
    contents = ['null', '[]', '  ', '{"content": ["not text"]}', '{"error": "denied"}']
    tool = MCPResearchTool(client=SimpleNamespace(call_tool_sync=Mock(return_value=contents)))
    assert tool.search("q") == []


def test_tavily_filters_bad_items_and_applies_local_limit(monkeypatch):
    items = [None, {"url": "bad", "content": " "}, {"url": " ", "content": "bad"},
             {"url": " https://example.org ", "content": "x", "title": None, "score": "NaN"},
             {"url": "https://example.net", "content": "y", "score": 1}]
    monkeypatch.setattr("requests.post", lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: {"results": items}))
    results = WebSearchTool("dummy").search("q", 1)
    assert [(e.title, e.source, e.content, e.score) for e in results] == [("网页资料", "https://example.org", "x", 0)]


@pytest.mark.parametrize("payload", [{}, None, {"results": {}}, {"results": None}])
def test_malformed_web_response_is_not_a_successful_empty_result(payload, monkeypatch):
    monkeypatch.setattr("requests.post", lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: payload))
    with pytest.raises(ToolError, match="格式"):
        WebSearchTool("dummy").search("q")


def test_missing_server_command_is_permanent():
    client = MCPClient(MCPServerConfig("nonexistent-local-command-for-offline-test"))
    with pytest.raises(ToolError, match="命令") as error:
        client.call_tool_sync("search", {})
    assert not isinstance(error.value, TransientToolError)


def test_bad_web_json_is_a_tool_error(monkeypatch):
    bad = SimpleNamespace(status_code=200, json=Mock(side_effect=ValueError("bad json")))
    monkeypatch.setattr("requests.post", Mock(return_value=bad))
    with pytest.raises(ToolError, match="格式"):
        WebSearchTool("dummy").search("q")


def test_meta_filters_non_text_before_limiting(monkeypatch):
    import sys

    from research_agent.tools import MetaSearchTool

    ddgs = Mock()
    ddgs.return_value.text.return_value = [{"href": "h", "body": 42}, {"href": "s", "body": "valid"}]
    monkeypatch.setitem(sys.modules, "ddgs", SimpleNamespace(DDGS=ddgs))
    monkeypatch.setitem(sys.modules, "ddgs.exceptions", SimpleNamespace(
        DDGSException=RuntimeError, RatelimitException=ConnectionError, TimeoutException=TimeoutError,
    ))
    assert MetaSearchTool().search("q", 1)[0].content == "valid"
