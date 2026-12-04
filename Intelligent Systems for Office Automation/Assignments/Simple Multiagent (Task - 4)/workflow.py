from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents import assign_priority, classify_email, suggest_response


class EmailState(TypedDict, total=False):
    email: str
    category: str
    classification_reason: str
    priority: str
    priority_reason: str
    suggested_reply: str
    final_report: str


def build_final_report(state):
    report = (
        "SMART EMAIL ANALYSIS REPORT\n"
        f"Category: {state.get('category', '')}\n"
        f"Priority: {state.get('priority', '')}\n\n"
        f"Classification Reason: {state.get('classification_reason', '')}\n\n"
        f"Priority Reason: {state.get('priority_reason', '')}\n\n"
        f"Suggested Reply:\n{state.get('suggested_reply', '')}"
    )
    return {"final_report": report}


@lru_cache(maxsize=1)
def build_workflow():
    graph = StateGraph(EmailState)

    graph.add_node("classification", classify_email)
    graph.add_node("priority", assign_priority)
    graph.add_node("response", suggest_response)
    graph.add_node("final_report", build_final_report)

    graph.add_edge(START, "classification")
    graph.add_edge("classification", "priority")
    graph.add_edge("priority", "response")
    graph.add_edge("response", "final_report")
    graph.add_edge("final_report", END)

    return graph.compile()


def analyze_email(email):
    if not email or not email.strip():
        raise ValueError("Please enter email content before analyzing.")

    workflow = build_workflow()
    return workflow.invoke({"email": email.strip()})
