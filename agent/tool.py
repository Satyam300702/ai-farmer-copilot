from langchain_core.tools import tool
import math
@tool
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b



@tool
def multiply(a:int, b: int) -> int:
    """Multiply two numbers"""
    return a*b

@tool
def subtract(a: float, b: float) -> float:
    """Subtract b from a."""
    return a - b

@tool
def divide(a: float, b: float) -> float:
    """Divide a by b."""
    if b == 0:
        raise ValueError("Cannot divide by zero.")

    return a / b

@tool
def power(base: float, exponent: float) -> float:
    """Raise a number to a given power."""
    return base ** exponent

@tool
def circle_area(radius: float) -> float:
    """Calculate area of a circle."""

    if radius < 0:
        raise ValueError("Radius cannot be negative.")

    return math.pi * radius ** 2

tools = [add, subtract,power, multiply, divide, circle_area]