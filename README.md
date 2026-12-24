# 多 Agent 行业研究与报告系统

[![CI](https://github.com/liuyusheng-ai/langgraph-mcp-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/liuyusheng-ai/langgraph-mcp-research-agent/actions/workflows/ci.yml)

给它一个行业问题，它先拆成子问题，再用网页搜索、本地资料和 MCP 工具找证据，最后写出带编号引用的报告。找不到证据时，它会说明资料不足，不编结论。

工具会超时，搜索会返回空，模型会编。这个项目主要解决两件事：出错以后怎么继续，以及怎么证明它答对了。

先说清楚评测到了哪一步：评测用的是 30 道技术问答，不是行业研究题；真实评测只接了网页搜索，没有接本地资料和 MCP；拆题和写作是同一个模型的两段提示词。

[![30 道题、两种配置的逐题结果](docs/images/matrix.png)](https://liuyusheng-ai.github.io/cases/research-agent.html)

30 道题，每题用两种配置各跑一次：上半部分带 Planner，下半部分直接拿原问题去搜。**[在网页上点开任意一题，看它查了什么、花了多久、写了什么 →](https://liuyusheng-ai.github.io/cases/research-agent.html)**

## 结果

| 真实搜索，30 题 | 有 Planner | 无 Planner |
| --- | --- | --- |
| 事实题要点召回（15 题，68 个要点） | **60.3%** | 48.5% |
| 对比题要点召回（10 题，45 个要点） | 33.3% | **37.8%** |
| 没有答案的 5 道题，正确拒答 | 5/5 | 5/5 |
| 有答案的 25 道题，误拒 | 0 | 0 |
| 平均 token | 1396 | 708 |
| 每题搜索次数 | 3 | 1 |
| 模型用时 P50（不含搜索） | 5.1 s | 3.7 s |

规划和写作用本地的 `qwen3.5:4b`，裁判用另一家的 `gemma3:4b`，网页搜索是免费接口。

- **先规划不总是划算。** 事实题多答到 11.8 个百分点（95% 区间 1.4 到 22.5，p = 0.098），方向像是有用，但只有 15 道题，还不能下定论。对比题没有变好。代价是搜索从 1 次变成 3 次，token 约翻倍，模型用时多四成左右。总耗时不能直接比，原因见[搜索波动](docs/evaluation.md#搜索波动)。应该按题型决定拆不拆。
- **裁判自己也会错。** 抽 85 条判断请更强的模型复核，一致率 82.4%。引用忠实度的原始分是 99%，按抽检误差校正后约 85%，但抽到的引用只有 29 条，其中 4 条误判，95% 区间很宽，是 68% 到 93%。
- **拒答 5/5 要打折扣看。** 写作提示词里举的例子（未来、私人、资料里不存在），正好就是这 5 道题的三种类型。
- **8 种故障都按预期处理。** 超时、限流、参数错误、重复调用、预算用完、中断恢复、工具没配置、一条资料都没有。

题量小，每种配置只跑了一遍，差异只能看方向。这组结果来自 11 月的版本，之后收紧了超时和引用提取，真实评测没有重跑。怎么计分、哪些数字不能直接信，见[评测说明](docs/evaluation.md)。

## 一次真实运行

![F14：什么是 ReAct 智能体范式？](docs/images/run-f14.png)

第三次检索试了两遍，每遍 20 秒，都超时了。系统记下这次失败，用已有的 6 条资料写完报告，裁判判四个要点都答到，但第二个“按思考-行动-观察的循环执行”其实没写全：报告说了边思考边交互，没有提“观察”。搜 ReAct 还搜出两篇讲前端框架 React 的文章，报告没有引用它们。

## 怎么工作

```mermaid
flowchart LR
  Q["问题"] --> P["Planner<br/>拆成子问题"]
  P --> S["Researcher<br/>子问题 × 工具"]
  S -->|"有证据"| W["Writer<br/>带引用的报告"]
  S -->|"没有证据"| X["停止<br/>说明资料不足"]
  S <-->|"预算 · 超时 · 重试 · 去重"| T["网页搜索<br/>本地 RAG<br/>MCP"]
  S -.->|"每次调用后保存"| C[("SQLite 检查点")]
```

模型只负责拆题和写作。能不能调用工具、什么时候停，由程序决定。

| 会出的问题 | 怎么处理 | 代码和测试 |
| --- | --- | --- |
| 工具卡住、断网、限流 | 每次尝试有时限，只重试这类临时错误。重试合并成一次调用，只扣一次预算 | [agent.py](research_agent/agent.py) · [测试](tests/test_reliability.py) |
| 参数写错 | 再试也没用，立刻返回 | [agent.py](research_agent/agent.py) · [测试](tests/test_reliability.py) |
| 反复查同一件事 | 同一个工具加上规范化后相同的子问题，只执行一次 | [agent.py](research_agent/agent.py) · [测试](tests/test_agent.py) |
| 跑到一半进程没了 | 每次工具调用后都写检查点，恢复时查过的不再查 | [checkpoint.py](research_agent/checkpoint.py) · [测试](tests/test_checkpoint.py) |
| 一条资料都没有 | 不进 Writer，直接说明资料不足 | [agent.py](research_agent/agent.py) · [测试](tests/test_agent.py) |
| 调用成功，但没查到东西 | 空结果、没配置、被拦下的分开记，成功率只算真正执行过的调用 | [evaluation.py](research_agent/evaluation.py) · [测试](tests/test_evaluation.py) |

全部规则、检查点状态和 MCP 接入方式见 [Harness 说明](docs/harness.md)。

## 跑起来

Python 3.10 以上，不需要 API Key，也不用接模型。

```bash
git clone https://github.com/liuyusheng-ai/langgraph-mcp-research-agent
cd langgraph-mcp-research-agent
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 演示网页 + 本地资料 + 仓库自带的 MCP 服务
.venv/bin/python cli.py "LangGraph、RAG 与 MCP 在企业 Agent 中如何协作" --offline --demo-mcp
```

终端先打印报告和来源，再列出每次工具调用。默认预算 8 次，第 9 次会被拦下：

```text
web_search  success          2 条  尝试 1 次  0 ms    LangGraph、RAG 与 MCP 在企业 Agent 中如何协作
mcp         success          3 条  尝试 1 次  280 ms  LangGraph、RAG 与 MCP 在企业 Agent 中如何协作
web_search  empty            0 条  尝试 1 次  0 ms    LangGraph
……
mcp         budget_exhausted 0 条  尝试 0 次  0 ms    RAG
```

结果一节的评测数字，用下面的命令从仓库里的存档就能重新算出来，不联网，也不调用模型：

```bash
.venv/bin/python -m pytest -q
.venv/bin/python eval/run_eval.py --out eval/runs/offline    # 15 个研究任务 + 8 个故障场景
.venv/bin/python eval/run_real_eval.py --audit               # 重新汇总，拆开搜索和模型用时，校正裁判误差
.venv/bin/python eval/compare.py                             # 两组差异、95% 区间、p 值
.venv/bin/python eval/run_real_eval.py --agreement --column reviewer_claude    # 裁判一致率
```

## 还没做到的

- **召回率不高。** 模型只有 4B，资料是一两百字的搜索摘要。换大模型、抓网页全文能提高多少，还没有测。
- **角色是串行的。** Planner 和 Writer 用同一个模型，不协商。专家并行、互相反驳的场景放在[多 Agent 上市公司研究系统](https://github.com/liuyusheng-ai/langgraph-multi-agent-equity-research)里做。
- **本地 RAG 是关键词匹配。** 没有接向量索引，也没有重排序。
- **MCP 每次新开会话。** 简单可靠，但多几百毫秒，调用频繁时应该复用连接。

## 目录

```text
research_agent/
  agent.py         LangGraph 图、入口路由、Researcher 的执行约束
  tools.py         网页搜索、本地 RAG、MCP 三类工具，统一输出 Evidence
  mcp_client.py    官方 MCP SDK 客户端
  checkpoint.py    SQLite 检查点
  evaluation.py    完成率、调用成功率、有效结果率、引用覆盖率
  deadline.py      把单次尝试的剩余时间传给工具
  llm.py           规划与写作：离线实现和 Ollama 本地模型
eval/
  run_eval.py      离线任务和故障场景
  run_real_eval.py 真实模型和搜索，两组对照
  real_results.py  汇总、核对、裁判一致率
  compare.py       两组差异的区间和检验
  real/            题目、搜索缓存、逐题结果、复核表
examples/          本地 stdio MCP 服务
tests/             自动化测试
docs/              评测说明、Harness 说明
```
