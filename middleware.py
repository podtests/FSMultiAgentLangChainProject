"""
middleware.py — All pipeline middleware.

Rules (as per your spec):
- NO class-based middleware.
- ONLY @wrap_model_call and @wrap_tool_call decorators.
- Each middleware is a focused, single-responsibility function.
"""

import json
import time
import logging
from typing import Callable

from langchain.agents.middleware import (
    wrap_model_call,
    wrap_tool_call,
    ModelRequest,
    ModelResponse,
)
from langchain.messages import ToolMessage

logger = logging.getLogger("qa_pipeline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")


# ─────────────────────────────────────────────────────────────
# 1. RETRY MIDDLEWARE
#    Retries failed model calls up to 3 times with exponential backoff.
# ─────────────────────────────────────────────────────────────
@wrap_model_call
def retry_on_failure(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Retry model calls up to 3 times on transient errors."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            return handler(request)
        except Exception as exc:
            if attempt == max_retries - 1:
                logger.error("Model call failed after %d retries: %s", max_retries, exc)
                raise
            wait = 2 ** attempt  # 1s, 2s, 4s
            logger.warning("Model call failed (attempt %d/%d): %s. Retrying in %ds...",
                           attempt + 1, max_retries, exc, wait)
            time.sleep(wait)


# ─────────────────────────────────────────────────────────────
# 2. LOGGING MIDDLEWARE
#    Logs every model call: token counts, latency, agent name.
# ─────────────────────────────────────────────────────────────
@wrap_model_call
def log_model_calls(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Log model request/response metadata for observability."""
    msg_count = len(request.state.get("messages", []))
    tool_count = len(request.tools) if request.tools else 0
    logger.info("→ MODEL CALL | messages=%d | tools_available=%d", msg_count, tool_count)

    start = time.perf_counter()
    response = handler(request)
    elapsed = time.perf_counter() - start

    # Try to get usage metadata if available
    usage = getattr(response, "usage_metadata", None)
    tokens_info = f"tokens={usage}" if usage else ""
    logger.info("← MODEL RESP | latency=%.2fs | %s", elapsed, tokens_info)
    return response


# ─────────────────────────────────────────────────────────────
# 3. TOOL ERROR HANDLER MIDDLEWARE
#    Catches tool exceptions and returns a friendly ToolMessage
#    so the agent can self-correct rather than crash.
# ─────────────────────────────────────────────────────────────
@wrap_tool_call
def handle_tool_errors(request, handler):
    """
    Catch tool execution errors and return a structured ToolMessage
    so the LLM can understand what went wrong and retry or adjust.
    """
    try:
        return handler(request)
    except Exception as exc:
        tool_name = request.tool_call.get("name", "unknown_tool")
        error_msg = (
            f"Tool '{tool_name}' raised an error: {type(exc).__name__}: {exc}. "
            "Please check your inputs and try again, or choose a different approach."
        )
        logger.error("Tool error in '%s': %s", tool_name, exc)
        return ToolMessage(
            content=error_msg,
            tool_call_id=request.tool_call["id"],
        )


# ─────────────────────────────────────────────────────────────
# 4. TOOL CALL LOGGER MIDDLEWARE
#    Logs every tool invocation with its arguments.
# ─────────────────────────────────────────────────────────────
@wrap_tool_call
def log_tool_calls(request, handler):
    """Log every tool invocation and its result for traceability."""
    tool_name = request.tool_call.get("name", "?")
    args = request.tool_call.get("args", {})
    # Truncate long args for readability
    args_str = json.dumps(args)[:200]
    logger.info("🔧 TOOL CALL: %s | args=%s", tool_name, args_str)

    start = time.perf_counter()
    result = handler(request)
    elapsed = time.perf_counter() - start

    result_preview = ""
    if hasattr(result, "content"):
        result_preview = str(result.content)[:150]
    logger.info("✅ TOOL DONE: %s | %.2fs | result_preview=%s", tool_name, elapsed, result_preview)
    return result


# ─────────────────────────────────────────────────────────────
# 5. CONTEXT INJECTION MIDDLEWARE
#    Injects pipeline context (current step, BDD scenarios, etc.)
#    into the model request so each agent is aware of the workflow state.
# ─────────────────────────────────────────────────────────────
@wrap_model_call
def inject_pipeline_context(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """
    Prepend a context summary to the system prompt so the agent
    always knows the current pipeline state (what's been done so far).
    """
    state = request.state

    context_parts = []
    if state.get("current_step"):
        context_parts.append(f"Current pipeline step: {state['current_step']}")
    if state.get("bdd_scenarios"):
        preview = state["bdd_scenarios"][:300]
        context_parts.append(f"BDD Scenarios generated (preview): {preview}...")
    if state.get("jira_issue_keys"):
        context_parts.append(f"Jira issues created: {', '.join(state['jira_issue_keys'])}")
    if state.get("playwright_scripts"):
        files = list(state["playwright_scripts"].keys())
        context_parts.append(f"Playwright scripts: {', '.join(files)}")
    if state.get("github_pr_url"):
        context_parts.append(f"GitHub PR: {state['github_pr_url']}")
    if state.get("test_passed") is not None:
        context_parts.append(f"Tests passed: {state['test_passed']}")

    if not context_parts:
        return handler(request)

    context_block = "\n\n[PIPELINE CONTEXT]\n" + "\n".join(f"• {c}" for c in context_parts)

    # Append context to the existing system message or create one
    existing_sys = request.state.get("__system_prompt__", "")
    updated_request = request.override(
        system_prompt=(existing_sys + context_block).strip()
    ) if hasattr(request, "override") else request

    return handler(updated_request)


# ─────────────────────────────────────────────────────────────
# MIDDLEWARE SETS (compose per agent)
# ─────────────────────────────────────────────────────────────

# Standard set: all agents use this
STANDARD_MIDDLEWARE = [
    log_model_calls,
    retry_on_failure,
    log_tool_calls,
    handle_tool_errors,
]

# Extended set: agents that need pipeline context awareness
PIPELINE_AWARE_MIDDLEWARE = [
    inject_pipeline_context,
    log_model_calls,
    retry_on_failure,
    log_tool_calls,
    handle_tool_errors,
]