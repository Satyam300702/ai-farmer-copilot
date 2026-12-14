from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from rag.config import DATABASE_URL
from agent.state import FarmerState
from psycopg_pool import ConnectionPool

from psycopg.rows import dict_row
from dotenv import load_dotenv
from agent.node import (
    query_analyzer_node,
    location_required_node
)
from agent.vision_node import vision_node
from agent.rag_node import rag_node
from agent.weather_tool import weather_node
from agent.answer_node import answer_node

from agent.router import (
    route_after_analyzer,
    route_after_vision,
    route_after_rag, 
    route_after_weather
)
import os
from dotenv import load_dotenv
import time
from functools import wraps
from agent.input_guardrails import (input_guardrails_node,
    route_after_input_guardrails,
    input_guardrail_response_node
    
)

load_dotenv()

POSTGRES_URL = os.getenv("POSTGRES_URI")
NODE_LATENCIES = []

def timed_node(node_name, node_function):
    @wraps(node_function)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()

        try:
            return node_function(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start_time

            NODE_LATENCIES.append({
                "node_name": node_name,
                "latency_seconds": round(elapsed, 6)
            })

            print(
                f"[NODE LATENCY] {node_name}: "
                f"{elapsed:.3f} seconds"
            )

    return wrapper


builder = StateGraph(FarmerState)



builder.add_node(
    "query_analyzer",
    timed_node("query_analyzer",query_analyzer_node)
)

builder.add_node(
    "vision",
    timed_node("vision",vision_node)
)


builder.add_node(
    "rag",
    timed_node("rag", rag_node)
)



builder.add_node(
    "weather",
    timed_node("weather", weather_node)
)

builder.add_node(
    "location_required",
    timed_node("location_required", location_required_node)
)

builder.add_node(
    "answer",
    timed_node("answer", answer_node)
)


builder.add_node(
    "input_guardrails",
    timed_node("input_guardrails", input_guardrails_node)
)

builder.add_node(
    "input_blocked",
    timed_node(
        "input_blocked",
        input_guardrail_response_node
    )
)



builder.add_edge(
    START,
    "input_guardrails"
)

builder.add_conditional_edges(
    "input_guardrails",
    route_after_input_guardrails,
    {
        "query_analyzer": "query_analyzer",
        "input_blocked": "input_blocked"
    }
)

builder.add_edge(
    "input_blocked",
    END
)




builder.add_conditional_edges(
    "query_analyzer",
    route_after_analyzer,
    {
        "vision": "vision",
        "rag": "rag",
        "weather": "weather",
        "location_required": "location_required",
        "answer": "answer"
    }
)

builder.add_conditional_edges(
    "vision",
    route_after_vision,
    {
        "rag": "rag",
        "weather": "weather",
        "location_required": "location_required",
        "answer": "answer"
    }
)



builder.add_conditional_edges(
    "rag",
    route_after_rag,
    {
        "weather": "weather",
        "location_required": "location_required",
        "answer": "answer"
    }
)




builder.add_conditional_edges(
    "weather",
    route_after_weather,
    {
        "answer": "answer"
    }
)



builder.add_edge(
    "location_required",
    "answer"
)



builder.add_edge(
    "answer",
    END
)




pool = ConnectionPool(
    POSTGRES_URL,
    min_size=1,
    max_size=5,
    kwargs={
        "autocommit": True,
        "row_factory": dict_row,
        "prepare_threshold": 0
    },
    open=False
)

pool.open(wait=True)

checkpointer = PostgresSaver(pool)
checkpointer.setup()

graph = builder.compile(checkpointer=checkpointer)
