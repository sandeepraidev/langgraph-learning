
from langchain.messages import HumanMessage

from math_agent.agent.graph import build_agent

agent = build_agent()

result = agent.invoke({
    "messages": [HumanMessage(content="Add 3 and 4.")]
})

for msg in result["messages"]:
    msg.pretty_print()