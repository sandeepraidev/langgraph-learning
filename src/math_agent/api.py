from fastapi import FastAPI
from pydantic import BaseModel
from langchain.messages import HumanMessage
from math_agent.agent.graph import build_agent
from logger import get_logger

logger = get_logger("MATH_API")

app = FastAPI(
    title="Agentic AI API",
    description="FastAPI wrapper for LangGraph agentic workflow",
    version="1.0.0"
)

# Build agent ONCE at startup
agent = build_agent()


class AgentRequest(BaseModel):
    prompt: str


class AgentResponse(BaseModel):
    answer: str
    llm_calls: int


@app.post("/math-agent/run", response_model=AgentResponse)
def run_agent(request: AgentRequest):
    logger.info(f"Received request: {request.prompt}")

    result = agent.invoke({
        "messages": [HumanMessage(content=request.prompt)]
    })

    final_answer = result["messages"][-1].content

    logger.info(f"Final answer: {final_answer}")
    logger.info(f"LLM calls used: {result.get('llm_calls')}")

    return {
        "answer": final_answer,
        "llm_calls": result.get("llm_calls", 0)
    }