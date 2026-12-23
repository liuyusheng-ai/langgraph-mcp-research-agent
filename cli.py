"""Command-line demo for the research Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from research_agent import ResearchAgent
from research_agent.checkpoint import SQLiteCheckpointStore
from research_agent.llm import clean_controls
from research_agent.mcp_client import MCPClient, MCPServerConfig
from research_agent.tools import ResearchToolbox


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="需要研究的问题")
    parser.add_argument("--run-id", help="运行 ID，新任务默认自动分配，不覆盖已有任务")
    parser.add_argument("--resume", action="store_true", help="按 --run-id 继续原任务或读取已保存的结果")
    parser.add_argument("--offline", action="store_true", help="强制使用演示网页资料，忽略 TAVILY_API_KEY")
    parser.add_argument("--checkpoint-db", default="research_checkpoints.db",
                        help="SQLite 路径，默认 %(default)s，:memory: 表示仅本次有效")
    parser.add_argument("--demo-mcp", action="store_true", help="连接仓库自带的本地 stdio MCP 服务")
    args = parser.parse_args()
    if args.resume and not args.run_id:
        parser.error("--resume 需要同时指定 --run-id")

    client = None
    if args.demo_mcp:
        server = Path(__file__).resolve().parent / "examples" / "demo_mcp_server.py"
        client = MCPClient(MCPServerConfig(command=sys.executable, args=[str(server)]))
    agent = ResearchAgent(
        toolbox=ResearchToolbox.default(mcp_client=client, offline=args.offline),
        checkpoints=SQLiteCheckpointStore(args.checkpoint_db),
    )
    try:
        result = agent.run(args.query, args.run_id, args.resume)
    except ValueError as exc:
        parser.error(str(exc))
    print(clean_controls(result["report"]))
    print("\n--- Tool calls ---")
    for call in result.get("tool_calls", []):
        line = (
            f"{call['tool']:<11} {call['status']:<16} {call['result_count']} 条  "
            f"尝试 {call.get('attempts', '-')} 次  {call.get('elapsed_ms', '-')} ms  {call['query']}"
        )
        print(clean_controls(line).replace("\n", " "))
    print("\n--- Evaluation ---")
    print(json.dumps(result["evaluation"], ensure_ascii=False, indent=2))
    print("\nrun_id=" + clean_controls(result["run_id"]).replace("\n", " "))


if __name__ == "__main__":
    main()
