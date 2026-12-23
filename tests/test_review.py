import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from research_agent import ResearchAgent
from research_agent.checkpoint import SQLiteCheckpointStore
from research_agent.evaluation import evaluate_run
from research_agent.llm import OllamaResearchModel
from research_agent.mcp_client import MCPClient, MCPServerConfig
from research_agent.models import TransientToolError
from research_agent.tools import LocalRAGTool, ResearchToolbox

ROOT = Path(__file__).resolve().parents[1]


def test_timeout_does_not_block_interpreter_shutdown():
    subprocess.run([sys.executable, "-c", """
import time
from research_agent import ResearchAgent
from research_agent.tools import ResearchToolbox
from research_agent.checkpoint import SQLiteCheckpointStore
class Block:
    name, available = 'block', True
    def search(self, query, limit):
        time.sleep(6)
agent = ResearchAgent(ResearchToolbox([Block()]), checkpoints=SQLiteCheckpointStore(':memory:'), timeout_seconds=.1)
call = agent.run('q')['tool_calls'][0]
assert (call['status'],call['attempts']) == ('timeout',2)
"""], cwd=ROOT, timeout=3, check=True)


@pytest.mark.parametrize("body,coverage,unknown,done", [
    ("结论 [1]。\n## 参考来源\n补充 [2]。![img](https://example.org)", 1, [], True),
    ("结论 [1]。\n## 参考来源\n补充 [99]。", .5, [99], False),
    ("结论 [1]。\n## 参考来源\n[1] A\n[2] B", .5, [], True),
    ("结论 [1]。\n参考资料：\n[1] A\n[2] B", .5, [], True),
    ("## 研究结论 [1]", .5, [], False),
])
def test_writer_cannot_define_reference_boundary(body, coverage, unknown, done):
    model = OllamaResearchModel()
    model.chat = Mock(return_value=body)
    evidence = [dict(title=t, content=t, source=t) for t in "AB"]
    report = model.write_report("q", evidence)
    metrics = evaluate_run(dict(status="completed", evidence=evidence, report=report))
    assert metrics["citation_coverage"] == coverage
    assert metrics["unknown_citations"] == unknown
    assert metrics["task_completed"] is done
    assert report.count("## 参考来源") == 1
    assert "![img](" not in report


@pytest.mark.parametrize("bad", [dict(plan="abc"), dict(tool_calls=[1]), dict(remaining_budget=9),
                                 dict(evidence=[{"source": "a"}]), dict(plan=[" "])])
def test_corrupt_resume_fails_before_search(bad):
    store = SQLiteCheckpointStore(":memory:")
    store.save("r", dict(run_id="r", query="q", status="planned", plan=["q"]) | bad)
    tool = LocalRAGTool()
    tool.search = Mock(return_value=[])
    with pytest.raises(ValueError, match="检查点"):
        ResearchAgent(ResearchToolbox([tool]), checkpoints=store).run("q", "r", resume=True)
    tool.search.assert_not_called()


def test_concurrent_processes_only_search_once(tmp_path):
    db = str(tmp_path / "runs.db")
    store = SQLiteCheckpointStore(db)
    store.save("r", dict(run_id="r", query="q", status="planned", plan=["q"]))
    log = tmp_path / "calls"
    started, release = Event(), Event()

    class Slow(LocalRAGTool):
        def search(self, query, limit):
            log.write_text("first\n")
            started.set()
            assert release.wait(8)
            return []

    agent = ResearchAgent(ResearchToolbox([Slow()]), checkpoints=store)
    with ThreadPoolExecutor(1) as pool:
        run = pool.submit(agent.run, "q", "r", True)
        try:
            assert started.wait(3)
            subprocess.run([sys.executable, "-c", """
import sys
from research_agent import ResearchAgent
from research_agent.tools import LocalRAGTool, ResearchToolbox
from research_agent.checkpoint import SQLiteCheckpointStore
class Other(LocalRAGTool):
    def search(self, query, limit):
        with open(sys.argv[2], 'a') as log:
            print('second',file=log)
        return []
try:
    ResearchAgent(ResearchToolbox([Other()]), checkpoints=SQLiteCheckpointStore(sys.argv[1])).run('q','r',True)
except ValueError as exc:
    assert '检查点' in str(exc)
""", db, str(log)], timeout=5, check=True, cwd=ROOT)
            assert log.read_text().splitlines() == ["first"]
        finally:
            release.set()
        assert run.result()["status"] == "insufficient_evidence"


def test_debug_identifies_error_location_without_exception_text(caplog):
    tool = LocalRAGTool()
    tool.search = Mock(side_effect=RuntimeError("private-data"))
    with caplog.at_level(logging.DEBUG, logger="research_agent.agent"):
        ResearchAgent(ResearchToolbox([tool]), checkpoints=SQLiteCheckpointStore(":memory:")).run("q")
    assert "RuntimeError" in caplog.text and "private-data" not in caplog.text


@pytest.mark.skipif(os.name != "posix", reason="POSIX process check")
def test_mcp_timeout_reaps_child(tmp_path):
    pid = tmp_path / "pid"
    code = "import os,time,sys;open(sys.argv[1],'w').write(str(os.getpid()));time.sleep(20)"
    client = MCPClient(MCPServerConfig(sys.executable, ["-c", code, str(pid)], timeout_seconds=1))
    with pytest.raises(TransientToolError) as caught:
        client.call_tool_sync("search", {})
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)
    assert "未响应" in str(caught.value)


def test_plain_model_reference_list_is_not_body():
    metrics = evaluate_run({"report": "结论 [1]。\n参考资料：\n[1] A\n[2] B", "evidence": [{}, {}]})
    assert metrics["citation_coverage"] == .5


def test_crashed_research_worker_releases_lock(tmp_path):
    db = str(tmp_path / "resume.db")
    store = SQLiteCheckpointStore(db)
    store.save("r", dict(run_id="r", query="RAG", status="planned", plan=["RAG"]))
    child = subprocess.run([sys.executable, "-c", """
import os, sys
from research_agent.checkpoint import SQLiteCheckpointStore
store = SQLiteCheckpointStore(sys.argv[1])
with store.running("r", resume=True), store.research_lock("r"):
    os._exit(17)
""", db], cwd=ROOT, timeout=5)
    assert child.returncode == 17
    agent = ResearchAgent(ResearchToolbox([LocalRAGTool()]), checkpoints=store)
    assert agent.run("ignored", "r", resume=True)["status"] == "completed"


@pytest.mark.parametrize("tail", ["[1] 补充说明 [99]。", "[99] 伪造编号"])
def test_numbered_line_after_forged_heading_does_not_hide_unknown_ids(tail):
    model = OllamaResearchModel()
    model.chat = Mock(return_value="结论 [1]。\n## 参考来源\n" + tail)
    evidence = [dict(title="A", content="A", source="A")]
    report = model.write_report("q", evidence)
    metrics = evaluate_run(dict(status="completed", evidence=evidence, report=report))
    assert metrics["unknown_citations"] == [99]
    assert not metrics["task_completed"]
