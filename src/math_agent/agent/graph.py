from typing import Literal
from langgraph.graph import StateGraph, START, END
from math_agent.agent.state import MessagesState
from math_agent.agent.nodes import llm_call, tool_node

from logger import get_logger

logger = get_logger("GRAPH")

def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        logger.info("Tool call detected → routing to tool_node")
        return "tool_node"

    logger.info("No tool call → ending graph")
    return END


def build_agent():
    logger.info("Building LangGraph agent")

    graph = StateGraph(MessagesState)

    graph.add_node("llm_call", llm_call)
    graph.add_node("tool_node", tool_node)

    graph.add_edge(START, "llm_call")
    graph.add_conditional_edges(
        "llm_call",
        should_continue,
        ["tool_node", END]
    )
    graph.add_edge("tool_node", "llm_call")

    logger.info("LangGraph agent compiled")
    return graph.compile()