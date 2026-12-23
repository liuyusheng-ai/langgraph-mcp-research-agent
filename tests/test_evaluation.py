from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eval import run_eval, run_real_eval as real
from research_agent.evaluation import evaluate_run, percentile
from research_agent.models import Evidence


def report_metrics(body):
    return evaluate_run({
        "status": "completed", "evidence": [{"source": "a"}, {"source": "b"}],
        "report": f"# 带编号的问题 [9]\n\n{body}\n\n## 参考来源\n\n[1] A\n[2] B [8]",
    })


def test_only_body_citations_affect_coverage_and_unknown_ids():
    metrics = report_metrics("结论 [1][1]。")
    assert metrics["citation_coverage"] == 0.5
    assert metrics["unknown_citations"] == []
    assert metrics["task_completed"]


@pytest.mark.parametrize("body", ["结论没有引用", "", "[1]"])
def test_bibliography_alone_is_not_a_completed_report(body):
    metrics = evaluate_run({"status": "completed", "evidence": [{"source": "a"}],
                            "report": f"# 标题\n{body}\n## 参考来源\n[1] A"})
    assert not metrics["task_completed"]


def test_citations_after_punctuation_stay_with_the_preceding_claim():
    claims = real.cited_sentences("第一段完整结论。 [2][1] 第二段没有引用。\n有用[2]！\n第三句有效结论[1]。")
    assert claims == [("第一段完整结论。", [1, 2]), ("有用！", [2]), ("第三句有效结论。", [1])]


@pytest.mark.parametrize("text", ["答案不是这样", "未给出", "是否", "是或否", ""])
def test_invalid_judge_labels_fail_loudly(text):
    with pytest.raises(ValueError, match="裁判"):
        real.yes(text)


def test_nearest_rank_percentile_exact_rank():
    assert percentile(list(range(1, 31)), 50) == 15
    assert percentile([10, 1], 50) == 1
    assert percentile(list(range(1, 21)), 95) == 19
    assert percentile([2, 1, 3], 50) == 2


def test_claim_with_mixed_valid_and_invalid_ids_cannot_receive_credit(tmp_path, monkeypatch):
    search = SimpleNamespace(name="web", available=True, search=Mock(return_value=[Evidence("t", "content", "s", "web")]))
    monkeypatch.setattr(real.OllamaResearchModel, "chat", lambda *a, **kw: "一条带有虚假编号的结论[1][2]。")
    judge = Mock()
    judge.chat.return_value = "是"
    questions = [{"id": "one", "type": "factual", "question": "q", "key_points": ["p"]}]
    rows, judgements, _ = real.run_config("no_planner", questions, search,
                                           SimpleNamespace(model="stub", tool_timeout=1), judge, tmp_path)
    assert rows[0]["claims"][0]["supported"] is False
    assert rows[0]["unknown_citations"] == [2]
    assert [j["kind"] for j in judgements] == ["key_point"]
    assert judge.chat.call_count == 1


def test_partial_run_reports_actual_denominators():
    rows = [{"id": "q", "type": "factual", "status": "insufficient_evidence", "refused": True,
             "unknown_citations": [], "claims": [], "key_points": [{"point": "p", "covered": False}],
             "tool_calls": [], "evidence_count": 0, "latency_ms": 1, "prompt_tokens": 0, "completion_tokens": 0}]
    summary = real.summarize(rows)
    assert summary["key_points"] == 1
    assert summary["key_point_recall"] == 0
    assert summary["citation_faithfulness"] is None
    assert summary["key_point_recall_comparative"] is None
    meta = {"model": "m", "judge": "j", "search": "test", "spot_check": 0}
    md = real.render_markdown(meta, {"planner": summary}, {"planner": rows})
    assert "25 道" not in md and "0/0" not in md and "None%" not in md
    assert "1 道可回答题" in md


def test_outage_does_not_receive_correct_refusal_credit(tmp_path):
    from research_agent.models import ToolError

    search = SimpleNamespace(name="web", available=True, search=Mock(side_effect=[ToolError("down"), []]))
    questions = [{"id": name, "type": "unanswerable", "question": name} for name in ("outage", "empty")]
    rows, _, _ = real.run_config("no_planner", questions, search,
                                  SimpleNamespace(model="stub", tool_timeout=1), Mock(), tmp_path)
    summary = real.summarize(rows)
    assert summary["correct_refusals"] == 1
    assert summary["unanswerable"] == 2
    assert summary["retrieval_failures"] == 1
    assert rows[0]["tool_calls"][0]["attempts"] == 1


def test_raw_refusals_include_outages():
    rows = [dict(type="factual", status="insufficient_evidence", refused=True, key_points=[],
                 claims=[], tool_calls=[dict(status="timeout")], evidence_count=0,
                 latency_ms=1, prompt_tokens=0, completion_tokens=0)]
    summary = real.summarize(rows)
    assert summary["retrieval_failures"] == 1
    assert summary["false_refusals"] == 0
    assert summary["raw_answerable_refusals"] == 1


def test_offline_renderer_preserves_snapshot_precision():
    import json
    from pathlib import Path

    snapshot = Path(run_eval.__file__).with_name("results.json")
    data = json.loads(snapshot.read_text(encoding="utf-8"))
    rate = data["summary"]["effective_result_rate"]
    data["summary"].setdefault("answerable", sum(row["answerable"] for row in data["research"]))
    assert f"{rate:.2%}" in run_eval.render_markdown(data)
