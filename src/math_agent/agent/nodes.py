from langchain_ollama import ChatOllama
from langchain.messages import SystemMessage, ToolMessage

from logger import get_logger
from math_agent.agent.tools import TOOLS,TOOLS_BY_NAME

logger = get_logger("NODES")

# Initialize Ollama model
model = ChatOllama(
    model="qwen3",
    temperature=0,
)

model_with_tools = model.bind_tools(TOOLS)


def llm_call(state: dict):
    logger.info("Entering llm_call")
    logger.info(f"Messages so far: {len(state['messages'])}")

    response = model_with_tools.invoke(
        [SystemMessage(
            content="You are a helpful assistant tasked with performing arithmetic."
        )] + state["messages"]
    )

    if getattr(response, "tool_calls", None):
        logger.info(f"LLM requested tools: {[t['name'] for t in response.tool_calls]}")
    else:
        logger.info("LLM responded without tool calls")

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }


def tool_node(state: dict):
    logger.info("Entering tool_node")

    results = []
    last_message = state["messages"][-1]

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        logger.info(f"Executing tool: {tool_name} with args {tool_args}")

        tool = TOOLS_BY_NAME[tool_name]
        output = tool.invoke(tool_args)

        logger.info(f"Tool result: {output}")

        results.append(
            ToolMessage(
                content=str(output),
                tool_call_id=tool_call["id"]
            )
        )

    return {"messages": results}