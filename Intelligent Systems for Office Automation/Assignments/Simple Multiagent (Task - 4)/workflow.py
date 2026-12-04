"""LangGraph workflow for the Smart Email Analyzer.

The workflow runs three agents in sequence and shares a single state dictionary
between them:

    START -> classification_agent -> priority_agent -> response_agent -> END
"""

from __future__ import annotations

from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents import classification_agent, priority_agent, response_agent


class EmailState(TypedDict, total=False):
    """Shared state passed between the agents."""

    email: str
    category: str
    confidence: float
    classification_reason: str
    priority: str
    priority_reason: str
    suggested_reply: str
    reply_source: str


def build_workflow():
    """Create and compile the sequential LangGraph workflow."""
    graph = StateGraph(EmailState)

    graph.add_node("classification_agent", classification_agent)
    graph.add_node("priority_agent", priority_agent)
    graph.add_node("response_agent", response_agent)

    graph.add_edge(START, "classification_agent")
    graph.add_edge("classification_agent", "priority_agent")
    graph.add_edge("priority_agent", "response_agent")
    graph.add_edge("response_agent", END)

    return graph.compile()


@lru_cache(maxsize=1)
def get_workflow():
    """Compile the workflow once and reuse it for later requests."""
    return build_workflow()


def run_analysis(email_text: str) -> EmailState:
    """Run the full multi-agent analysis for ``email_text``.

    Args:
        email_text: The raw email content entered by the user.

    Returns:
        The final shared state containing the category, priority, reasons,
        suggested reply, and reply source.

    Raises:
        ValueError: If the email text is empty or only whitespace.
    """
    if not isinstance(email_text, str) or not email_text.strip():
        raise ValueError("Please enter email content before analyzing.")

    workflow = get_workflow()
    return workflow.invoke({"email": email_text.strip()})
