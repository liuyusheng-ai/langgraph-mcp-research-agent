import sys
from pathlib import Path

import pytest

# Make `research_agent` and `eval` importable when pytest runs from the repository root.
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def offline_environment(monkeypatch):
    """A developer's shell settings must not turn a demo test into a live search."""
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
