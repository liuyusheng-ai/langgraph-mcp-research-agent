import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eval.run_real_eval import CachedSearch
from research_agent.deadline import attempt_deadline
from research_agent.models import Evidence, TransientToolError


def cached(path, search):
    return CachedSearch(SimpleNamespace(name="web", available=True, search=search), path)


def hit(source):
    return [Evidence(title="result", content="text", source=source, tool="web")]


def test_late_search_does_not_change_memory_or_disk(tmp_path, monkeypatch):
    path = tmp_path / "cache.json"
    now = [1.0]
    monkeypatch.setattr("research_agent.deadline.time.monotonic", lambda: now[0])

    def delayed(query, limit):
        now[0] = 4.0
        return hit("late")

    tool = cached(path, delayed)
    with attempt_deadline(3.0), pytest.raises(TimeoutError):
        tool.search("q")
    assert not path.exists()
    assert not tool.cache


def test_overlapping_misses_use_one_backend_response(tmp_path):
    started, release = Event(), Event()

    def paused(query, limit):
        started.set()
        assert release.wait(2)
        return hit("shared")

    backend = Mock(side_effect=paused)
    path = tmp_path / "cache.json"
    tool = cached(path, backend)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(tool.search, "q")
        assert started.wait(1)
        second = pool.submit(tool.search, "q")
        release.set()
        assert first.result() == second.result() == hit("shared")
    assert backend.call_count == 1
    assert json.loads(path.read_text())["3:q"][0]["source"] == "shared"


def test_disk_failure_does_not_publish_uncommitted_result(tmp_path):
    path = tmp_path / "absent" / "cache.json"
    tool = cached(path, Mock(return_value=hit("a")))
    with pytest.raises(OSError):
        tool.search("q")
    assert not tool.cache


def test_empty_hits_are_shared_but_errors_and_other_limits_are_not(tmp_path):
    path = tmp_path / "cache.json"
    backend = Mock(side_effect=[TransientToolError("busy"), [], hit("next")])
    tool = cached(path, backend)
    with pytest.raises(TransientToolError):
        tool.search("q")
    assert tool.search("q") == []
    assert cached(path, backend).search("q") == []
    assert tool.search("q", limit=1) == hit("next")
    assert backend.call_count == 3


def test_bad_evidence_is_rejected_before_cache_publication(tmp_path):
    from research_agent.models import ToolError

    path = tmp_path / "cache.json"
    tool = cached(path, Mock(return_value=[Evidence("t", " ", "s", "web")]))
    with pytest.raises(ToolError):
        tool.search("q")
    assert not tool.cache
    assert not path.exists()
