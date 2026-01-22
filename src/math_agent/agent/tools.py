from langchain.tools import tool

from logger import get_logger

logger = get_logger("TOOLS")


@tool
def add(a: int, b: int) -> int:
    """
    Add two integers and return the result.
    """
    logger.info(f"add() called with a={a}, b={b}")
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """
    Multiply two integers and return the result.
    """
    logger.info(f"multiply() called with a={a}, b={b}")
    return a * b


@tool
def divide(a: int, b: int) -> float:
    """
    Divide a by b and return the result.
    """
    logger.info(f"divide() called with a={a}, b={b}")
    return a / b


TOOLS = [add, multiply, divide]
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}