from unittest.mock import Mock

import pytest

from research_agent import ResearchAgent
from research_agent.checkpoint import SQLiteCheckpointStore
from research_agent.llm import DemoResearchModel, OllamaResearchModel, _json_list
from research_agent.tools import LocalRAGTool, ResearchToolbox


def test_planner_parses_brackets_in_json_strings():
    assert _json_list('说明：["[RAG] 的变化", "MCP"]') == ["[RAG] 的变化", "MCP"]


def test_planner_rejects_non_strings_and_normalized_duplicates(monkeypatch):
    model = OllamaResearchModel()
    monkeypatch.setattr(model, "chat", Mock(return_value='[null, {}, " Key  Word ", "key word", "RAG", "MCP"]'))
    assert model.plan("rag") == ["rag", "Key  Word", "MCP"]


def test_empty_writer_response_can_be_retried_from_researched(monkeypatch):
    model = OllamaResearchModel(plan_queries=False)
    monkeypatch.setattr(model, "chat", Mock(side_effect=["  ", "有效回答 [1]"]))
    store = SQLiteCheckpointStore(":memory:")
    agent = ResearchAgent(ResearchToolbox([LocalRAGTool()]), model, store)
    with pytest.raises(ValueError, match="空"):
        agent.run("RAG", "test")
    assert store.load("test")["status"] == "researched"
    restored = agent.run("ignored", "test", resume=True)
    assert restored["evaluation"]["task_completed"]


def test_whitespace_before_refusal_is_not_marked_completed():
    class Refusal(DemoResearchModel):
        def write_report(self, query, evidence):
            return " \n资料不足：缺少本次数据。"

    agent = ResearchAgent(ResearchToolbox([LocalRAGTool()]), Refusal(), SQLiteCheckpointStore(":memory:"))
    result = agent.run("RAG")
    assert result["status"] == "insufficient_evidence"
    assert result["stopped_reason"] == "evidence_not_relevant"


def test_ollama_request_contract_and_token_accounting(monkeypatch):
    import io
    import json

    response = io.BytesIO(json.dumps({
        "message": {"content": "回答 [1]"}, "prompt_eval_count": 12, "eval_count": 3,
    }).encode())
    opened = Mock(return_value=response)
    monkeypatch.setattr("urllib.request.urlopen", opened)
    model = OllamaResearchModel(model="fixture", timeout_seconds=7)
    assert model.chat("rules", "query", role="writer") == "回答 [1]"
    request = opened.call_args.args[0]
    assert request.full_url == "http://localhost:11434/api/chat"
    assert opened.call_args.kwargs["timeout"] == 7
    payload = json.loads(request.data)
    assert payload["model"] == "fixture"
    assert payload["messages"] == [{"role": "system", "content": "rules"}, {"role": "user", "content": "query"}]
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0
    assert response.closed
    assert len(model.calls) == 1
    assert model.calls[0]["role"] == "writer"
    assert model.calls[0]["prompt_tokens"] == 12
    assert model.calls[0]["completion_tokens"] == 3


def test_planner_ablation_uses_original_question_without_chat(monkeypatch):
    model = OllamaResearchModel(plan_queries=False)
    chat = Mock(side_effect=AssertionError("planner should be disabled"))
    monkeypatch.setattr(model, "chat", chat)
    assert model.plan("原问题") == ["原问题"]
    chat.assert_not_called()


def test_ollama_refusal_does_not_append_conclusions_or_references(monkeypatch):
    model = OllamaResearchModel()
    monkeypatch.setattr(model, "chat", Mock(return_value="资料不足：时间范围不匹配。\n后续猜测 [1]"))
    assert model.write_report("q", [{"title": "t", "content": "c", "source": "s"}]) == "资料不足：时间范围不匹配。"


@pytest.mark.parametrize("data", [
    b'{"partial":',
    b'{"error": "raw private response"}',
    b'{"message":{"content":null}}',
    b'{"message":{"content":"partial"},"done":false}',
    b'{"message":{"content":"partial"},"done_reason":"length"}',
    b'{"message":{"content":"reply"},"eval_count":-1}',
    b'{"message":{"content":"reply"},"prompt_eval_count":"2"}',
])
def test_bad_model_response_closes_stream_and_never_records_success(monkeypatch, data):
    import io

    response = io.BytesIO(data)
    monkeypatch.setattr("urllib.request.urlopen", Mock(return_value=response))
    model = OllamaResearchModel()
    with pytest.raises(ValueError, match="Ollama") as error:
        model.chat("system", "question")
    assert "private" not in str(error.value)
    assert response.closed
    assert not model.calls


def test_model_transport_error_does_not_expose_url_or_request(monkeypatch):
    from urllib.error import URLError

    monkeypatch.setattr("urllib.request.urlopen", Mock(side_effect=URLError("raw private request")))
    with pytest.raises(RuntimeError, match="Ollama") as error:
        OllamaResearchModel().chat("system", "question")
    assert "private" not in str(error.value)


@pytest.mark.parametrize("plan", ["rag", [None], ["  "], ["rag", 2]])
def test_malformed_plans_do_not_search_or_replace_the_started_snapshot(plan):
    model = Mock(spec=DemoResearchModel)
    model.plan.return_value = plan
    tool = LocalRAGTool()
    tool.search = Mock(return_value=[])
    store = SQLiteCheckpointStore(":memory:")
    agent = ResearchAgent(ResearchToolbox([tool]), model, store)
    with pytest.raises(ValueError, match="Planner"):
        agent.run("rag", run_id="recover")
    tool.search.assert_not_called()
    assert store.load("recover")["status"] == "started"
