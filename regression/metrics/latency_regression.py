
import csv
import json
import math
import statistics
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------
# Project setup
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from agent.graph import graph


DATASET_PATH = (
    PROJECT_ROOT
    / "regression"
    / "datasets"
    / "ai_farmer_copilot_rag_weather_dataset_20.json"
    
)

RESULTS_DIR = PROJECT_ROOT / "regression" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_CSV = RESULTS_DIR / "latency_after_embedding_cache.csv"
NODE_CSV = RESULTS_DIR / "latency_nodes_after_embedding_cache.csv"
SUMMARY_JSON = RESULTS_DIR / "latency_summary_after_embedding_cache.json"

# Set a target according to your application's requirements.
E2E_TARGET_SECONDS = 60.0


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def percentile(values, p):
    if not values:
        return None

    ordered = sorted(values)
    index = max(0, math.ceil((p / 100) * len(ordered)) - 1)
    return round(ordered[index], 4)


def save_csv(path, rows, fields):
    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    temp_path.replace(path)


def extract_answer(state):
    if not isinstance(state, dict):
        return ""

    for key in ("final_answer", "answer", "response", "output"):
        value = state.get(key)
        if isinstance(value, str) and value.strip():
            return value

    messages = state.get("messages", [])
    if messages:
        for message in reversed(messages):
            content = getattr(message, "content", None)
            if isinstance(content, str) and content.strip():
                return content

    return ""


# --------------------------------------------------
# One graph run with node-level timing
# --------------------------------------------------

def run_latency_test(query, test_id):
    config = {
        "configurable": {
            "thread_id": f"latency_{uuid.uuid4().hex}"
        }
    }

    graph_input = {
        "user_input": query,
        "messages": [],
    }

    start = time.perf_counter()

    # Track node timings from actual graph update events.
    node_rows = []
    node_start = start
    previous_node = None
    executed_nodes = []
    final_state = {}

    # These are distinct from true answer-token TTFT.
    first_graph_event_seconds = None
    answer_node_start = None
    answer_node_end = None

    # LangGraph may emit both node updates and model message chunks.
    # Message chunks can provide answer-token TTFT when the answer LLM
    # actually streams token chunks.
    answer_first_token_seconds = None
    answer_token_chunks = 0
    answer_stream_supported = False

    stream_modes = ["updates", "messages"]

    try:
        for event in graph.stream(
            graph_input,
            config=config,
            stream_mode=stream_modes,
        ):
            now = time.perf_counter()

            if not isinstance(event, tuple) or len(event) != 2:
                continue

            mode, chunk = event

            if first_graph_event_seconds is None:
                first_graph_event_seconds = now - start

            if mode == "updates" and isinstance(chunk, dict):
                # The update key identifies the node that just completed.
                for node_name, state_update in chunk.items():
                    # Attribute elapsed time to the node whose update
                    # just arrived. This is wall-clock node time inferred
                    # from sequential graph events.
                    if previous_node is not None:
                        duration = now - node_start
                        node_rows.append({
                            "test_id": test_id,
                            "node_name": previous_node,
                            "duration_seconds": round(duration, 4),
                        })

                        if previous_node == "answer":
                            answer_node_end = now

                    if node_name not in executed_nodes:
                        executed_nodes.append(node_name)

                    previous_node = node_name
                    node_start = now

                    if node_name == "answer":
                        answer_node_start = now

                    if isinstance(state_update, dict):
                        final_state.update(state_update)

            elif mode == "messages":
                # Expected shape: (message_chunk, metadata)
                if not isinstance(chunk, tuple) or len(chunk) != 2:
                    continue

                message_chunk, metadata = chunk
                metadata = metadata if isinstance(metadata, dict) else {}

                node_name = metadata.get("langgraph_node")

                if node_name != "answer":
                    continue

                content = getattr(message_chunk, "content", None)

                if isinstance(content, str) and content:
                    answer_stream_supported = True
                    answer_token_chunks += 1

                    if answer_first_token_seconds is None:
                        answer_first_token_seconds = now - start

        end = time.perf_counter()

        # Close the last node timing interval.
        if previous_node is not None:
            duration = end - node_start
            node_rows.append({
                "test_id": test_id,
                "node_name": previous_node,
                "duration_seconds": round(duration, 4),
            })

            if previous_node == "answer":
                answer_node_end = end

        end_to_end = end - start

        answer = extract_answer(final_state)

        # Sum repeated node runs as well, if the same node executed
        # more than once during this graph invocation.
        node_totals = {}
        for row in node_rows:
            name = row["node_name"]
            node_totals[name] = (
                node_totals.get(name, 0.0)
                + row["duration_seconds"]
            )

        # IMPORTANT:
        # The "rag" node duration includes whatever the node performs,
        # such as retrieval, context construction, and any model calls.
        # It is not a pure retrieval duration unless the rag node itself
        # has been instrumented.
        retrieval_seconds = None
        if "rag" in node_totals:
            retrieval_seconds = node_totals["rag"]

        generation_seconds = node_totals.get("answer")

        # TTFT is reported only when actual answer-node message chunks
        # were observed. Otherwise it remains unavailable.
        true_answer_ttft = answer_first_token_seconds

        result = {
            "test_id": test_id,
            "query": query,
            "status": "SUCCESS" if answer else "NO_ANSWER",
            "executed_nodes": json.dumps(executed_nodes),
            "end_to_end_seconds": round(end_to_end, 4),
            "first_graph_event_seconds": (
                round(first_graph_event_seconds, 4)
                if first_graph_event_seconds is not None
                else None
            ),
            "answer_ttft_seconds": (
                round(true_answer_ttft, 4)
                if true_answer_ttft is not None
                else None
            ),
            "answer_stream_supported": answer_stream_supported,
            "answer_token_chunks": answer_token_chunks,
            "retrieval_node_seconds": (
                round(retrieval_seconds, 4)
                if retrieval_seconds is not None
                else None
            ),
            "answer_node_seconds": (
                round(generation_seconds, 4)
                if generation_seconds is not None
                else None
            ),
            "generation_llm_seconds": None,
            "retrieval_pure_seconds": None,
            "tokens_per_second": None,
            "answer_characters": len(answer),
            "e2e_target_seconds": E2E_TARGET_SECONDS,
            "e2e_target_pass": end_to_end <= E2E_TARGET_SECONDS,
            "error": "",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }

        return result, node_rows

    except Exception as exc:
        end = time.perf_counter()

        return {
            "test_id": test_id,
            "query": query,
            "status": "ERROR",
            "executed_nodes": json.dumps(executed_nodes),
            "end_to_end_seconds": round(end - start, 4),
            "first_graph_event_seconds": (
                round(first_graph_event_seconds, 4)
                if first_graph_event_seconds is not None
                else None
            ),
            "answer_ttft_seconds": None,
            "answer_stream_supported": False,
            "answer_token_chunks": 0,
            "retrieval_node_seconds": None,
            "answer_node_seconds": None,
            "generation_llm_seconds": None,
            "retrieval_pure_seconds": None,
            "tokens_per_second": None,
            "answer_characters": 0,
            "e2e_target_seconds": E2E_TARGET_SECONDS,
            "e2e_target_pass": False,
            "error": f"{type(exc).__name__}: {exc}",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }, node_rows


# --------------------------------------------------
# Summary
# --------------------------------------------------

def build_summary(results):
    successful = [
        row for row in results
        if row["status"] in {"SUCCESS", "NO_ANSWER"}
    ]

    e2e_values = [
        row["end_to_end_seconds"]
        for row in successful
        if row["end_to_end_seconds"] is not None
    ]

    ttft_values = [
        row["answer_ttft_seconds"]
        for row in successful
        if row["answer_ttft_seconds"] is not None
    ]

    retrieval_values = [
        row["retrieval_node_seconds"]
        for row in successful
        if row["retrieval_node_seconds"] is not None
    ]

    generation_values = [
        row["answer_node_seconds"]
        for row in successful
        if row["answer_node_seconds"] is not None
    ]

    def avg(values):
        return round(statistics.mean(values), 4) if values else None

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "total_tests": len(results),
        "successful_runs": len(successful),
        "errors": sum(row["status"] == "ERROR" for row in results),
        "no_answer": sum(row["status"] == "NO_ANSWER" for row in results),
        "end_to_end_latency_seconds": {
            "average": avg(e2e_values),
            "median": (
                round(statistics.median(e2e_values), 4)
                if e2e_values else None
            ),
            "p95": percentile(e2e_values, 95),
            "minimum": min(e2e_values) if e2e_values else None,
            "maximum": max(e2e_values) if e2e_values else None,
            "target_seconds": E2E_TARGET_SECONDS,
            "passed_target": sum(
                row["e2e_target_pass"] for row in successful
            ),
        },
        "answer_ttft_seconds": {
            "average": avg(ttft_values),
            "median": (
                round(statistics.median(ttft_values), 4)
                if ttft_values else None
            ),
            "p95": percentile(ttft_values, 95),
            "measured_runs": len(ttft_values),
            "note": (
                "Only answer-node message chunks count. "
                "If the answer model does not stream, TTFT is unavailable."
            ),
        },
        "retrieval_node_latency_seconds": {
            "average": avg(retrieval_values),
            "note": (
                "This is total rag-node time, not pure vector-search time."
            ),
        },
        "answer_node_latency_seconds": {
            "average": avg(generation_values),
            "note": (
                "This is total answer-node time, not necessarily pure LLM time."
            ),
        },
        "pure_retrieval_latency": "Not instrumented yet",
        "pure_generation_latency": "Not instrumented yet",
    }


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset missing: {DATASET_PATH}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    cases = dataset.get("test_cases")

    if cases is None:
        cases = dataset.get("questions")

    if cases is None:
        raise ValueError(
            "Dataset must contain either 'test_cases' or 'questions'. "
            f"Available keys: {list(dataset.keys())}"
        )

    detail_fields = [
        "test_id",
        "query",
        "status",
        "executed_nodes",
        "end_to_end_seconds",
        "first_graph_event_seconds",
        "answer_ttft_seconds",
        "answer_stream_supported",
        "answer_token_chunks",
        "retrieval_node_seconds",
        "answer_node_seconds",
        "generation_llm_seconds",
        "retrieval_pure_seconds",
        "tokens_per_second",
        "answer_characters",
        "e2e_target_seconds",
        "e2e_target_pass",
        "error",
        "timestamp",
    ]

    node_fields = [
        "test_id",
        "node_name",
        "duration_seconds",
    ]

    results = []
    all_node_rows = []

    print("=" * 65)
    print("AI FARMER COPILOT - LATENCY EVALUATION")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Tests: {len(cases)}")
    print("=" * 65)

    for index, case in enumerate(cases, start=1):
        test_id = case["id"]
        query = case.get("query") or case.get("question")

        if not query:
            raise ValueError(
                f"Question/query field missing in dataset case: {case}"
            )
        # Plain text runner cannot test image input unless an image
        # is explicitly passed through the application's vision interface.
        if case.get("requires_image", False):
            print(f"\n[{index}/{len(cases)}] {test_id}: SKIPPED (image required)")
            results.append({
                "test_id": test_id,
                "query": query,
                "status": "SKIPPED",
                "executed_nodes": "[]",
                "end_to_end_seconds": None,
                "first_graph_event_seconds": None,
                "answer_ttft_seconds": None,
                "answer_stream_supported": False,
                "answer_token_chunks": 0,
                "retrieval_node_seconds": None,
                "answer_node_seconds": None,
                "generation_llm_seconds": None,
                "retrieval_pure_seconds": None,
                "tokens_per_second": None,
                "answer_characters": 0,
                "e2e_target_seconds": E2E_TARGET_SECONDS,
                "e2e_target_pass": False,
                "error": "Actual image input required",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })
            save_csv(DETAIL_CSV, results, detail_fields)
            continue

        print(f"\n[{index}/{len(cases)}] {test_id}: {query}")

        result, node_rows = run_latency_test(query, test_id)

        results.append(result)
        all_node_rows.extend(node_rows)

        save_csv(DETAIL_CSV, results, detail_fields)
        save_csv(NODE_CSV, all_node_rows, node_fields)

        print(f"Status: {result['status']}")
        print(f"End-to-end: {result['end_to_end_seconds']} s")
        print(f"Answer TTFT: {result['answer_ttft_seconds']}")
        print(f"Executed nodes: {result['executed_nodes']}")

    summary = build_summary(results)

    with open(SUMMARY_JSON, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("FINAL LATENCY SUMMARY")
    print("=" * 65)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nDetailed results: {DETAIL_CSV}")
    print(f"Node timings:     {NODE_CSV}")
    print(f"Summary:          {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
