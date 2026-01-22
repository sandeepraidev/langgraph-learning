from typing_extensions import TypedDict, Annotated
from langchain.messages import AnyMessage
import operator

from logger import get_logger

logger = get_logger("STATE")

class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int