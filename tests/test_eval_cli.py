import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eval import run_real_eval as real


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["eval/run_real_eval.py", *map(str, args)])
    return real.main()


def test_agreement_reads_selected_output_and_only_reviewed_rows(tmp_path, monkeypatch, capsys):
    (tmp_path / "spot_check.csv").write_text(
        "kind,judge,human\nclaim,是,否\nclaim,否,\nkey_point,是,是\n", encoding="utf-8")
    assert invoke(monkeypatch, "--agreement", "--out", tmp_path) == 0
    assert "1/2 = 50.0%" in capsys.readouterr().out


def test_agreement_cannot_compare_judge_with_itself(monkeypatch):
    assert invoke(monkeypatch, "--agreement", "--column", "judge") != 0


@pytest.mark.parametrize("name", ["spot_check.csv", "results.json", "RESULTS.md"])
def test_existing_review_or_results_are_never_overwritten(name, tmp_path, monkeypatch):
    existing = tmp_path / name
    existing.write_text("original", encoding="utf-8")
    run = Mock(return_value=([], [], []))
    monkeypatch.setattr(real, "run_config", run)
    monkeypatch.setattr(real, "MetaSearchTool", lambda: SimpleNamespace(name="x", available=True))
    monkeypatch.setattr(real, "summarize", lambda rows: {})
    monkeypatch.setattr(real, "render_markdown", lambda *args: "")
    assert invoke(monkeypatch, "--out", tmp_path) != 0
    run.assert_not_called()
    assert existing.read_text(encoding="utf-8") == "original"


def test_missing_search_backend_stops_before_model_and_writes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(real, "MetaSearchTool", lambda: SimpleNamespace(name="x", available=False))
    run = Mock(return_value=([], [], []))
    monkeypatch.setattr(real, "run_config", run)
    monkeypatch.setattr(real, "summarize", lambda rows: {})
    monkeypatch.setattr(real, "render_markdown", lambda *args: "")
    assert invoke(monkeypatch, "--out", tmp_path / "new") != 0
    assert "ddgs" in capsys.readouterr().out
    run.assert_not_called()
    assert not (tmp_path / "new").exists()


def test_archived_audit_is_read_only_and_never_calls_a_model(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("offline checks must not initialize live dependencies")

    monkeypatch.setattr(real, "OllamaResearchModel", unexpected)
    monkeypatch.setattr(real, "MetaSearchTool", unexpected)
    assert invoke(monkeypatch, "--audit") == 0
    out = capsys.readouterr().out
    assert "planner 要点" in out and "no_planner 要点" in out


def test_audit_rejects_incomplete_output(tmp_path, monkeypatch):
    (tmp_path / "results.json").write_text('{"rows": {}}', encoding="utf-8")
    assert invoke(monkeypatch, "--audit", "--out", tmp_path) != 0


@pytest.mark.parametrize("flags", [
    ("--limit", "-1"), ("--configs", "planner", "planner"), ("--tool-timeout", "nan"),
])
def test_invalid_run_options_fail_before_search_or_output(tmp_path, monkeypatch, flags):
    def unexpected():
        pytest.fail("invalid options must be checked before instantiating a backend")

    monkeypatch.setattr(real, "MetaSearchTool", unexpected)
    with pytest.raises(SystemExit) as exc:
        invoke(monkeypatch, "--out", tmp_path, *flags)
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_two_config_workflow_reuses_cache_and_exports_auditable_results(tmp_path, monkeypatch):
    """Exercise both graphs and all report writers. Only replace the two live transports."""
    import csv
    import json
    from collections import Counter

    from research_agent.models import Evidence

    roles = Counter()
    query = json.loads((real.OUT / "questions.json").read_text(encoding="utf-8"))["questions"][0]
    search = Mock(return_value=[Evidence("title", "text", "test://one", "web")])
    monkeypatch.setattr(real, "MetaSearchTool", lambda: SimpleNamespace(name="web", available=True, search=search))

    def fake_chat(self, system, user, role="chat"):
        roles[role] += 1
        self.calls.append({"role": role, "prompt_tokens": 2, "completion_tokens": 1})
        if role == "planner":
            return '["子问题"]'
        if role == "writer":
            return "这是一次流程测试 [1]。"
        assert role == "judge"
        return "否"

    monkeypatch.setattr(real.OllamaResearchModel, "chat", fake_chat)
    assert invoke(monkeypatch, "--limit", 1, "--out", tmp_path) == 0
    assert [call.args[0] for call in search.call_args_list] == [query["question"], "子问题"]
    assert roles == {"planner": 1, "writer": 2, "judge": 2 * (len(query["key_points"]) + 1)}
    result = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert result["summary"]["planner"]["avg_tokens"] == 6
    assert result["summary"]["no_planner"]["avg_tokens"] == 3
    for name in ("planner", "no_planner"):
        summary = result["summary"][name]
        assert summary["claims"] == 1
        assert summary["key_point_recall"] == summary["citation_faithfulness"] == 0
        assert summary["citation_coverage"] == 100
    assert "1 道可回答题" in (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    with (tmp_path / "spot_check.csv").open(encoding="utf-8-sig", newline="") as handle:
        checks = list(csv.DictReader(handle))
    assert len(checks) == roles["judge"] // 5
    assert all(row["judge"] == "否" and row["human"] == "" for row in checks)
    assert invoke(monkeypatch, "--audit", "--out", tmp_path) == 0
    assert invoke(monkeypatch, "--agreement", "--out", tmp_path) != 0


@pytest.mark.parametrize("invalid", [
    "kind,judge,human\nclaim,是,是\nclaim,否,错别字\n",
    "kind,judge,human\nclaim,是,是\nunknown,否,否\n",
    "kind,judge,human,human\nclaim,是,否,是\n",
    "kind,judge,human\nclaim,是,是\nclaim,否\n",
])
def test_agreement_fails_on_ambiguous_or_malformed_rows(tmp_path, monkeypatch, invalid):
    (tmp_path / "spot_check.csv").write_text(invalid, encoding="utf-8")
    assert invoke(monkeypatch, "--agreement", "--out", tmp_path) != 0


def test_agreement_reports_unreviewed_count_separately(tmp_path, monkeypatch, capsys):
    (tmp_path / "spot_check.csv").write_text("kind,judge,human\nclaim,是,是\nclaim,否,\n", encoding="utf-8")
    assert invoke(monkeypatch, "--agreement", "--out", tmp_path) == 0
    output = capsys.readouterr().out
    assert "1/1 = 100.0%" in output and "未复核 1" in output


@pytest.mark.parametrize("field", ["tool_success_rate", "avg_tokens", "latency_p95_s", "citation_coverage"])
def test_audit_rejects_inconsistent_aggregates(tmp_path, monkeypatch, field):
    import json

    # A corrupt summary in a throwaway export. Never edit the archived rows or labels.
    data = json.loads((real.OUT / "results.json").read_text(encoding="utf-8"))
    data["summary"]["planner"][field] = -1
    (tmp_path / "results.json").write_text(json.dumps(data), encoding="utf-8")
    assert invoke(monkeypatch, "--audit", "--out", tmp_path) != 0


def test_audit_separates_model_time_from_search_time(monkeypatch, capsys):
    """Total latency is not comparable: the second configuration found every search in the cache."""
    assert invoke(monkeypatch, "--audit") == 0
    out = capsys.readouterr().out
    assert "planner 每题搜索 3.0 次，共 90 次：5 毫秒内返回（缓存）65 次，超时 14 次。模型用时 P50 5.1 s" in out
    assert "no_planner 每题搜索 1.0 次，共 30 次：5 毫秒内返回（缓存）30 次，超时 0 次。模型用时 P50 3.7 s" in out


def test_audit_reports_the_corrected_scores_with_an_interval(monkeypatch, capsys):
    assert invoke(monkeypatch, "--audit") == 0
    out = capsys.readouterr().out
    assert "planner 按抽检校正：要点召回 64.5%" in out and "no_planner 按抽检校正：要点召回 61.5%" in out
    assert "引用忠实度 84.9%（95% 区间 67.8% 到 93.4%，抽检 29 条）" in out


def test_correction_weights_each_verdict_by_how_often_it_was_right():
    from eval.real_results import corrected_rate

    # 80 of 100 judged yes. Reviewed: 9 of 10 yes verdicts hold, 1 of 10 no verdicts should be yes.
    reviewed = [("是", "是")] * 9 + [("是", "否")] + [("否", "是")] + [("否", "否")] * 9
    rate, low, high = corrected_rate(80, 100, reviewed)
    assert rate == pytest.approx(74.0)
    assert 45 < low < rate < high < 85
    more = corrected_rate(80, 100, reviewed * 10)
    assert more[0] == pytest.approx(74.0) and more[2] - more[1] < (high - low) / 2


def test_correction_needs_reviews_of_both_verdicts():
    from eval.real_results import corrected_rate

    assert corrected_rate(80, 100, [("是", "是")]) is None
    assert corrected_rate(100, 100, [("是", "是")]) is not None
