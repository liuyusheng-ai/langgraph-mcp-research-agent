"""Client for tools exposed by a local MCP stdio server, using the official MCP Python SDK."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .deadline import remaining_timeout
from .models import ToolError, TransientToolError


@dataclass(frozen=True)
class MCPServerConfig:
    command: str
    args: list[str] = field(default_factory=list, repr=False)
    env: dict[str, str] | None = field(default=None, repr=False)
    timeout_seconds: float = 10.0


class MCPClient:
    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config

    async def list_tools(self) -> list[str]:
        return await self._bounded(self._list_tools)

    async def _list_tools(self) -> list[str]:
        async with self._session() as session:
            return await self._discover(session)

    @staticmethod
    async def _discover(session: Any) -> list[str]:
        names = []
        seen_cursors = set()
        page = await session.list_tools()
        while True:
            names.extend(tool.name for tool in page.tools)
            cursor = getattr(page, "nextCursor", None)
            if cursor is None:
                return names
            if cursor in seen_cursors:
                raise ToolError("MCP 工具列表分页游标重复")
            seen_cursors.add(cursor)
            page = await session.list_tools(cursor=cursor)

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> list[str]:
        return await self._bounded(lambda: self._call_tool(tool_name, arguments))

    async def _call_tool(self, tool_name: str, arguments: dict[str, Any]) -> list[str]:
        # Errors are raised after the session closes, so they are not wrapped in an ExceptionGroup.
        response = None
        async with self._session() as session:
            available = await self._discover(session)
            if tool_name in available:
                response = await session.call_tool(tool_name, arguments)
        if response is None:
            raise ToolError("MCP 服务没有工具与指定名称匹配，请用 list_tools 检查配置")
        if response.isError:
            raise ToolError("MCP 工具返回错误，请检查调用参数")
        return [item.text for item in response.content if item.type == "text"]

    def call_tool_sync(self, tool_name: str, arguments: dict[str, Any]) -> list[str]:
        return asyncio.run(self.call_tool(tool_name, arguments))

    async def _bounded(self, operation: Callable[[], Awaitable[list[str]]]) -> list[str]:
        timeout = remaining_timeout(self.config.timeout_seconds)
        try:
            return await asyncio.wait_for(operation(), timeout)
        except asyncio.TimeoutError as exc:
            raise TransientToolError(f"MCP 调用超过 {timeout:g} 秒未响应，已结束会话") from exc
        except (FileNotFoundError, PermissionError):
            raise ToolError("MCP 启动命令不存在或无执行权限") from None
        except OSError:
            raise TransientToolError("MCP 服务连接失败") from None

    def _session(self):
        from contextlib import asynccontextmanager

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=self.config.command, args=self.config.args, env=self.config.env
        )

        @asynccontextmanager
        async def session():
            # Child stderr can include raw arguments, credentials or result text.
            with open(os.devnull, "w") as errlog:
                async with stdio_client(params, errlog=errlog) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as client_session:
                        await client_session.initialize()
                        yield client_session

        return session()
