"""LangGraph Planner-Researcher-Writer agent with a bounded tool harness."""

import warnings

import langchain_core  # noqa: F401  It resets the warning filters, so it has to load first.

with warnings.catch_warnings():
    # LangGraph warns about its own defaults while it is imported.
    warnings.filterwarnings("ignore", message="The default value of `allowed_objects`")
    from .agent import ResearchAgent

__all__ = ["ResearchAgent"]
