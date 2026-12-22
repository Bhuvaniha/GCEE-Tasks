from __future__ import annotations

from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents import classification_agent, priority_agent, response_agent


class EmailState(TypedDict, total=False):
    email: str
    category: str
    confidence: float
    classification_reason: str
    priority: str
    priority_reason: str
    suggested_reply: str
    reply_source: str


def build_workflow():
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
    return build_workflow()


def run_analysis(email_text: str) -> EmailState:
    if not isinstance(email_text, str) or not email_text.strip():
        raise ValueError("Please enter email content before analyzing.")

    workflow = get_workflow()
    return workflow.invoke({"email": email_text.strip()})
