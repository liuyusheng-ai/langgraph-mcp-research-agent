# Harness 说明

模型只负责拆题和写作，其余由程序决定。这里写清楚每条规则、检查点怎么恢复、MCP 怎么接，以及已知的边界。

## 执行规则

| 规则 | 行为 |
| --- | --- |
| 调用预算 | 默认 8 次逻辑调用，重试合并为一次。用完后记 `budget_exhausted`，停止检索，用已有证据写报告 |
| 重复调用 | 同一工具加上规范化后相同的子问题记 `loop_blocked`，不执行、不扣预算 |
| 超时 | 每次尝试默认 5 秒。内置搜索和 MCP 按剩余时间限制请求与退避 |
| 重试 | 默认多试 1 次，只针对超时和临时错误（网络、429、5xx）。永久错误直接结束这次调用 |
| 工具没配置 | 记 `not_configured`，不计入成功率，避免“空跑也算成功” |
| 空结果 | 记 `empty`。调用成功但没有证据，单独算进有效结果率 |
| 没有证据 | 不进 Writer，直接输出“资料不足” |

`status=completed` 只表示 Writer 输出了报告。`evaluation.task_completed` 还要求正文有内容、有有效引用、没有越界的编号。引用覆盖率是正文引用过的不同来源数除以去重后的证据总数，它不判断引用的内容能不能支持结论。

## 断点恢复

每个节点结束、每次工具调用结束，都会把状态写进 SQLite。默认文件是当前目录的 `research_checkpoints.db`，`:memory:` 只在这一次运行里有效。

| 中断时的状态 | 用同一个 ID 加 `--resume` 之后 |
| --- | --- |
| `started` | 用原问题重新规划 |
| `planned` / `researching` | 沿用原计划和剩余预算，跳过已保存的调用 |
| `researched` | 用已有证据重试写作。没有证据就直接停止 |
| `completed` / `insufficient_evidence` | 读取原报告和评测，不再请求工具或模型 |

```bash
demo_id=$(.venv/bin/python -c 'import uuid; print(uuid.uuid4())')
.venv/bin/python cli.py "MCP 服务的权限与脱敏怎么设计" --offline --demo-mcp --checkpoint-db eval/runs/demo.db --run-id "$demo_id"
.venv/bin/python cli.py "原问题" --offline --demo-mcp --checkpoint-db eval/runs/demo.db --run-id "$demo_id" --resume
```

第二条命令读取同一个检查点，用的是保存下来的问题和报告。新建时用了已占用的 ID，或者恢复时 ID 不存在，都会报错。恢复中断的任务要沿用原来的模型、工具、数据库和 `run_id`。

### 并发

- 同一进程里，同一数据库、同一 ID 不能同时跑两次。
- 跨进程写入会比对上一次快照，旧结果不能覆盖新结果。看到“检查点已被其他进程更新”时，等对方结束后再恢复。双进程用例：`pytest -q tests/test_checkpoint.py -k late_writer`。
- 检索阶段按 ID 持有一把 SQLite 锁，锁文件在数据库旁边的 `.locks` 目录，进程退出就释放。
- 规划和写作仍可能并发，调用之后、落盘之前中断也可能重放。所以只接可以安全重试的检索工具。

## 接入 MCP

[mcp_client.py](../research_agent/mcp_client.py) 用官方 MCP Python SDK 连接 stdio 服务。先通过 `list_tools` 分页确认工具名，再调用，整次调用有时限。服务端返回 `isError` 记为永久错误。只接收文本块，空内容会被过滤。纯文本按内容生成稳定的 `mcp://` 标识，用来去重，不能拿它访问原网页。

[demo_mcp_server.py](../examples/demo_mcp_server.py) 是用 FastMCP 写的最小服务，测试和离线评测都通过它做真实的进程间往返。

```python
import sys

from research_agent.mcp_client import MCPClient, MCPServerConfig
from research_agent.tools import ResearchToolbox

client = MCPClient(MCPServerConfig(command=sys.executable, args=["examples/demo_mcp_server.py"]))
toolbox = ResearchToolbox.default(mcp_client=client, offline=True)
print(client.call_tool_sync("search", {"query": "MCP 权限", "limit": 1}))
```

默认丢弃 MCP 子进程的标准错误输出，防止服务端日志带出调用参数。

## 接入真实搜索和模型

`--offline` 强制网页工具用演示资料。省略它并设置了 `TAVILY_API_KEY` 时，查询会发给 Tavily。CLI 用规则规划、模板写作。真实模型和免 Key 搜索怎么接，见 [run_real_eval.py](../eval/run_real_eval.py)。

## 边界

- **权限**　研究员只执行预先配置的只读检索，模型不能运行命令。MCP 服务进程沿用启动用户的权限，只连接可信服务。上线还应给它独立权限、参数白名单和返回内容脱敏。
- **隐私**　检查点和评测缓存明文保存查询与证据，敏感资料要另做访问控制。
- **提示注入**　资料和指令分开传，报告里的链接和 HTML 会转义。这只能降低风险，展示模型写的 Markdown 时仍要安全渲染。
- **超时**　按每次尝试计算，重试会再给一次时限。普通工具跑在后台守护线程里，卡住不会拖住进程退出，但重试可能和上一次尝试重叠，所以工具自己也要设超时。MCP 保留子进程清理，超时后 SDK 可能再花一点时间。
- **日志**　把 `research_agent.agent` 的日志级别设为 DEBUG，可以看到未知异常的类型、函数名和行号，不记录异常正文。
