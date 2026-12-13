
import time
import uuid
from functools import wraps

from langchain_core.messages import HumanMessage

# Import your existing graph
from agent.graph import graph


# --------------------------------------------------
# 1. Measure individual node latency
# --------------------------------------------------

def timed_node(node_name, node_function):
    @wraps(node_function)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()

        try:
            return node_function(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            print(f"[LATENCY] {node_name}: {elapsed:.3f} seconds")

    return wrapper


# --------------------------------------------------
# 2. Test graph latency
# --------------------------------------------------

def main():
    question = "How should I irrigate wheat?"

    # A unique thread ID for this test
    config = {
        "configurable": {
            "thread_id": f"latency-test-{uuid.uuid4()}"
        }
    }

    # IMPORTANT:
    # Replace this state with the actual input fields
    # required by your FarmerState and graph.
    initial_state = {
        "messages": [HumanMessage(content=question)]
    }

    print("\nStarting AI Farmer Copilot latency test...")
    start = time.perf_counter()

    try:
        result = graph.invoke(initial_state, config=config)

        total_latency = time.perf_counter() - start

        print("\n========== LATENCY RESULTS ==========")
        print(f"Total graph latency: {total_latency:.3f} seconds")
        print("Graph execution completed successfully.")

        print("\n========== AI RESPONSE ==========")
        print(result)

    except Exception as error:
        total_latency = time.perf_counter() - start
        print(f"\nGraph execution failed: {error}")
        print(f"Time until failure: {total_latency:.3f} seconds")


if __name__ == "__main__":
    main()
