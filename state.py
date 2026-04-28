"""
state.py — Shared state schema, store, and checkpointer for the QA Pipeline.

All agents share WorkflowState via LangGraph's MemorySaver checkpointer and
an InMemoryStore for cross-agent data persistence.
"""

from typing import Optional
from typing_extensions import NotRequired
from langchain.agents.middleware import AgentState
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.memory import MemorySaver


# ─────────────────────────────────────────────
# 1. Custom State Schema
#    Extends AgentState (which already has "messages")
#    with our pipeline-specific fields.
# ─────────────────────────────────────────────
class WorkflowState(AgentState):
    """Shared state across all pipeline agents."""

    # Input from user
    requirements: NotRequired[str]

    # BDD Agent output
    bdd_scenarios: NotRequired[str]          # raw Gherkin text
    bdd_scenarios_list: NotRequired[list]    # parsed list of scenario dicts

    # Jira Agent output
    jira_issue_keys: NotRequired[list[str]]  # e.g. ["QA-101", "QA-102"]

    # Playwright Agent output
    playwright_scripts: NotRequired[dict]    # {filename: js_code}

    # GitHub Agent output
    github_pr_url: NotRequired[str]

    # Code Review Agent output
    code_review_report: NotRequired[str]

    # Test Runner Agent output
    test_results_raw: NotRequired[str]       # raw stdout/stderr
    test_passed: NotRequired[bool]

    # Analysis Agent output
    failure_analysis: NotRequired[str]
    bug_report: NotRequired[str]

    # Pipeline control
    current_step: NotRequired[str]
    pipeline_complete: NotRequired[bool]


# ─────────────────────────────────────────────
# 2. Shared Store (cross-agent persistence)
#    Swap InMemoryStore with RedisStore for production.
# ─────────────────────────────────────────────
store = InMemoryStore()


# ─────────────────────────────────────────────
# 3. Checkpointer (conversation/thread memory)
#    MemorySaver keeps state across invocations.
#    Swap with SqliteSaver or RedisSaver in production.
# ─────────────────────────────────────────────
checkpointer = MemorySaver()


# ─────────────────────────────────────────────
# 4. Store Helpers
# ─────────────────────────────────────────────
def save_to_store(namespace: tuple, key: str, value) -> None:
    """Persist a value in the shared store."""
    store.put(namespace, key, value)


def load_from_store(namespace: tuple, key: str):
    """Load a value from the shared store. Returns None if missing."""
    item = store.get(namespace, key)
    return item.value if item else None