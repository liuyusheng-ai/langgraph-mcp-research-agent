"""Web, local RAG and MCP research tools with one normalized interface."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Callable, Protocol

import requests

from .deadline import remaining_timeout
from .mcp_client import MCPClient
from .models import Evidence, ToolError, TransientToolError


class ResearchTool(Protocol):
    name: str
    available: bool

    def search(self, query: str, limit: int = 3) -> list[Evidence]:
        ...


def tokens(text: str) -> set[str]:
    """English words plus Chinese character bigrams, so partial Chinese phrases still match."""
    lowered = text.lower()
    words = set(re.findall(r"[a-z][a-z0-9_-]+", lowered))
    for run in re.findall(r"[一-鿿]+", lowered):
        words.update(run[i:i + 2] for i in range(len(run) - 1))
    return words


DEFAULT_KNOWLEDGE = [
    {
        "title": "LangGraph 工作流",
        "source": "local://langgraph-workflow",
        "content": (
            "LangGraph 使用共享状态和有向图组织 Agent 节点，适合包含规划、"
            "工具调用、条件路由和持久化的长流程任务。"
        ),
    },
    {
        "title": "RAG 证据链",
        "source": "local://rag-evidence",
        "content": (
            "RAG 应保存来源、切片和检索分数，并在生成阶段要求答案引用证据；"
            "当资料不足时应明确提示，而不是补写未经验证的事实。"
        ),
    },
    {
        "title": "MCP 工具协议",
        "source": "local://mcp-tools",
        "content": (
            "MCP 为模型上下文、资源与工具调用提供统一协议。客户端在调用工具前"
            "应获取工具 Schema，并对参数、超时和返回内容进行验证。"
        ),
    },
]


class LocalRAGTool:
    name = "local_rag"
    available = True

    def __init__(self, documents: list[dict[str, str]] | None = None) -> None:
        self.documents = DEFAULT_KNOWLEDGE if documents is None else documents

    def search(self, query: str, limit: int = 3) -> list[Evidence]:
        query_tokens = tokens(query)
        ranked: list[Evidence] = []
        for document in self.documents:
            overlap = len(query_tokens & tokens(f"{document['title']} {document['content']}"))
            if overlap == 0:
                continue
            ranked.append(
                Evidence(
                    title=document["title"],
                    content=document["content"],
                    source=document["source"],
                    tool=self.name,
                    score=float(overlap),
                )
            )
        return sorted(ranked, key=lambda item: item.score, reverse=True)[:limit]


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _web_evidence(results: object, source_key: str, content_key: str, limit: int) -> list[Evidence]:
    if not isinstance(results, list):
        raise ToolError("网页搜索返回格式异常，应为结果数组")
    evidence = []
    for item in results:
        if len(evidence) >= limit:
            break
        if not isinstance(item, dict):
            continue
        source, content = _text(item.get(source_key)), _text(item.get(content_key))
        if not source or not content:
            continue
        try:
            score = float(item.get("score", 0))
        except (TypeError, ValueError, OverflowError):
            score = 0.0
        evidence.append(Evidence(
            title=_text(item.get("title")) or "网页资料",
            content=content,
            source=source,
            tool="web_search",
            score=score if math.isfinite(score) else 0.0,
        ))
    return evidence


class WebSearchTool:
    """Tavily-backed web search with an explicit offline demo fallback."""

    name = "web_search"
    available = True

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = os.getenv("TAVILY_API_KEY") if api_key is None else api_key
        self.offline = LocalRAGTool(
            [
                {
                    "title": "公开资料：Agent 工程实践",
                    "source": "demo://web/agent-engineering",
                    "content": (
                        "企业 Agent 项目通常需要规划、检索、工具调用、来源追踪、"
                        "评测与安全控制，并通过回归测试保证迭代稳定性。"
                    ),
                },
                {
                    "title": "公开资料：多智能体协作",
                    "source": "demo://web/multi-agent",
                    "content": (
                        "多智能体系统可按 Planner、Researcher、Writer 划分职责，"
                        "使用共享状态传递任务、证据和最终报告。"
                    ),
                },
            ]
        )

    def search(self, query: str, limit: int = 3) -> list[Evidence]:
        if not self.api_key:
            return [
                Evidence(**{**item.to_dict(), "tool": self.name})
                for item in self.offline.search(query, limit)
            ]
        try:
            response = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.api_key,
                    "query": query,
                    "max_results": limit,
                    "search_depth": "basic",
                },
                timeout=remaining_timeout(10),
                allow_redirects=False,
            )
        except (requests.Timeout, requests.ConnectionError):
            raise TransientToolError("网页搜索连接失败或超时") from None
        if response.status_code == 429 or response.status_code >= 500:
            raise TransientToolError(f"网页搜索返回 {response.status_code}")
        if not 200 <= response.status_code < 300:
            raise ToolError(f"网页搜索请求被拒绝：{response.status_code}")
        try:
            payload = response.json()
        except ValueError:
            raise ToolError("网页搜索返回格式异常，应为 JSON") from None
        results = payload.get("results") if isinstance(payload, dict) else None
        return _web_evidence(results, "url", "content", limit)


class MetaSearchTool:
    """Key-free web search through the `ddgs` metasearch package (Bing, DuckDuckGo and others).

    Optional dependency: `pip install ddgs`. Snippets are short, so evidence is a search-result
    summary rather than the full page; that is the same shape Tavily's basic search returns.
    """

    name = "web_search"

    def __init__(
        self, backends: tuple[str, ...] = ("bing", "auto"), rounds: int = 3, backoff_seconds: float = 2.0
    ) -> None:
        self.backends = backends
        # Free backends sometimes answer "no results" for queries that do have results (soft rate
        # limiting); in a 90-query eval run a quarter of queries came back empty without retries.
        self.rounds = rounds
        self.backoff_seconds = backoff_seconds
        try:
            from ddgs import DDGS  # noqa: F401
            self.available = True
        except ImportError:
            self.available = False

    def search(self, query: str, limit: int = 3) -> list[Evidence]:
        import time

        from ddgs import DDGS
        from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

        last_error: Exception | None = None
        for round_index in range(self.rounds):
            if round_index:
                delay = self.backoff_seconds * round_index
                if delay >= remaining_timeout():
                    raise TimeoutError("剩余时间不足以再次搜索")
                time.sleep(delay)
            for backend in self.backends:
                try:
                    results = DDGS(timeout=remaining_timeout(8)).text(query, max_results=limit, backend=backend)
                except (RatelimitException, TimeoutException) as exc:
                    last_error = exc
                    continue
                except DDGSException:
                    # "No results found" from one backend: try the next one before calling it empty.
                    continue
                evidence = _web_evidence(results, "href", "body", limit)
                if evidence:
                    return evidence
        if last_error is not None:
            raise TransientToolError("网页搜索暂时不可用，请检查限流或超时")
        return []


class MCPResearchTool:
    """Calls one tool on an MCP server; without a client it reports itself as not configured."""

    name = "mcp"

    def __init__(
        self,
        client: MCPClient | None = None,
        tool_name: str = "search",
        argument_builder: Callable[[str, int], dict] | None = None,
    ) -> None:
        self.client = client
        self.tool_name = tool_name
        self.argument_builder = argument_builder or (
            lambda query, limit: {"query": query, "limit": limit}
        )

    @property
    def available(self) -> bool:
        return self.client is not None

    def search(self, query: str, limit: int = 3) -> list[Evidence]:
        if self.client is None:
            raise ToolError("MCP 服务未配置")
        contents = self.client.call_tool_sync(
            self.tool_name, self.argument_builder(query, limit)
        )
        evidence = []
        for content in contents:
            try:
                parsed = json.loads(content)
            except (TypeError, ValueError):
                parsed = content
            for item in parsed if isinstance(parsed, list) else [parsed]:
                if len(evidence) >= limit:
                    return evidence
                result = self._to_evidence(item)
                if result is not None:
                    evidence.append(result)
        return evidence

    def _to_evidence(self, item: object) -> Evidence | None:
        # Servers that return {"title", "source", "content"} keep their own source;
        # plain text gets a stable source from its content so duplicates collapse.
        fields = item if isinstance(item, dict) else {"content": item}
        content = _text(fields.get("content"))
        if not content:
            return None
        return Evidence(
            title=_text(fields.get("title")) or "MCP 结果",
            content=content,
            source=_text(fields.get("source")) or self._content_source(content),
            tool=self.name,
        )

    def _content_source(self, content: str) -> str:
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        return f"mcp://{self.tool_name}/{digest}"


@dataclass
class ResearchToolbox:
    tools: list[ResearchTool]

    @classmethod
    def default(cls, mcp_client: MCPClient | None = None, *, offline: bool = False) -> "ResearchToolbox":
        web = WebSearchTool(api_key="" if offline else None)
        return cls([web, LocalRAGTool(), MCPResearchTool(client=mcp_client)])
