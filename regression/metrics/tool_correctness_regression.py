
import csv
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

# --------------------------------------------------
# Project setup
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from agent.graph import graph
from regression.llm_judge import judge_model


DATASET_PATH = (
    PROJECT_ROOT
    / "regression"
    / "datasets"
    / "tool_correctness_golden_dataset_20.json"
)

RESULTS_DIR = PROJECT_ROOT / "regression" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULTS_DIR / "tool_correctness_results.csv"
TEMP_CSV_PATH = RESULTS_DIR / "tool_correctness_results.tmp"


# --------------------------------------------------
# LLM judge metric
# --------------------------------------------------

tool_correctness_metric = GEval(
    name="Tool Correctness",
    criteria=(
        "Evaluate whether the AI Farmer Copilot executed the appropriate "
        "LangGraph nodes for the user's query. Compare the expected node "
        "path and expected tool nodes with the actual executed node path. "
        "Reward appropriate tool selection, penalize missing required tools "
        "and unnecessary tools, and consider whether the query requires "
        "agricultural retrieval, weather information, a location clarification, "
        "or a general answer. Do not assume a tool ran merely because the "
        "final answer mentions its information. Judge only the execution "
        "evidence provided in the actual output. If the observed node path "
        "does not contain enough evidence, explain that limitation."
    ),
    evaluation_steps=[
        "Identify which nodes and tools the query requires.",
        "Compare expected nodes with the actual executed nodes.",
        "Check whether required tools were executed.",
        "Check whether unnecessary tools were executed.",
        "Assign a score from 0 to 1 and explain the decision."
    ],
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    model=judge_model,
    threshold=0.7,
)


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def normalize_node_name(node_name):
    """Normalize old dataset aliases to actual graph node names."""
    aliases = {
        "weather_tool": "weather",
    }
    return aliases.get(node_name, node_name)


def extract_final_answer(node_updates):
    """Extract the final answer from the answer node update."""
    for update in reversed(node_updates):
        if not isinstance(update, dict):
            continue

        for node_name, state_update in update.items():
            if node_name != "answer" or not isinstance(state_update, dict):
                continue

            for key in ("final_answer", "answer", "response", "output"):
                value = state_update.get(key)
                if isinstance(value, str) and value.strip():
                    return value

            messages = state_update.get("messages", [])
            if messages:
                last_message = messages[-1]
                content = getattr(last_message, "content", None)
                if isinstance(content, str):
                    return content

    return ""


def collect_executed_nodes(query, thread_id):
    """
    Run the graph and capture actual node names from graph updates.
    This uses execution evidence, not assumptions based on the answer.
    """
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    updates = list(
        graph.stream(
            {
                "user_input": query,
                "messages": [],
            },
            config=config,
            stream_mode="updates",
        )
    )

    executed_nodes = []

    for update in updates:
        if isinstance(update, dict):
            for node_name in update.keys():
                if node_name not in executed_nodes:
                    executed_nodes.append(node_name)

    final_answer = extract_final_answer(updates)

    return executed_nodes, final_answer


def atomic_write_csv(rows):
    """Save current results safely after every completed test."""
    fieldnames = [
        "test_id",
        "query",
        "expected_nodes",
        "actual_nodes",
        "expected_tool_nodes",
        "actual_tool_nodes",
        "node_path_match",
        "tool_selection_match",
        "judge_score",
        "judge_pass",
        "judge_reason",
        "final_answer",
        "status",
        "error",
        "duration_seconds",
        "timestamp",
    ]

    with open(TEMP_CSV_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    TEMP_CSV_PATH.replace(CSV_PATH)


# --------------------------------------------------
# Main regression runner
# --------------------------------------------------

def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    test_cases = dataset["test_cases"]
    results = []

    print("=" * 70)
    print("AI FARMER COPILOT - TOOL CORRECTNESS REGRESSION")
    print(f"Dataset: {DATASET_PATH.name}")
    print(f"Test cases: {len(test_cases)}")
    print("=" * 70)

    for index, case in enumerate(test_cases, start=1):
        test_id = case["id"]
        query = case["query"]

        # This test requires a real image, but the dataset runner currently
        # only supplies text. Do not pretend the vision node was tested.
        if case.get("requires_image", False):
            print(f"\n[{index}/{len(test_cases)}] {test_id}: SKIPPED")
            print("Reason: This test requires an actual image input.")

            results.append({
                "test_id": test_id,
                "query": query,
                "expected_nodes": json.dumps(case.get("expected_nodes", [])),
                "actual_nodes": "[]",
                "expected_tool_nodes": json.dumps(
                    case.get("expected_tool_nodes", [])
                ),
                "actual_tool_nodes": "[]",
                "node_path_match": "",
                "tool_selection_match": "",
                "judge_score": "",
                "judge_pass": "",
                "judge_reason": "Skipped: actual image input is required.",
                "final_answer": "",
                "status": "SKIPPED",
                "error": "",
                "duration_seconds": "",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })
            atomic_write_csv(results)
            continue

        print(f"\n[{index}/{len(test_cases)}] {test_id}")
        print(f"Query: {query}")

        started = datetime.now()

        try:
            actual_nodes, final_answer = collect_executed_nodes(
                query=query,
                thread_id=f"tool_correctness_{uuid.uuid4().hex}",
            )

            duration = (datetime.now() - started).total_seconds()

            # Dataset aliases are normalized to actual graph node names.
            expected_nodes = [
                normalize_node_name(name)
                for name in case.get("expected_nodes", [])
            ]

            expected_tools = [
                normalize_node_name(name)
                for name in case.get("expected_tool_nodes", [])
            ]

            # Ignore order for these membership checks, but preserve the
            # original execution order in the CSV for debugging.
            actual_node_set = set(actual_nodes)

            actual_tools = [
                name for name in actual_nodes
                if name in {"rag", "weather", "vision"}
            ]

            missing_nodes = sorted(set(expected_nodes) - actual_node_set)
            unexpected_nodes = sorted(actual_node_set - set(expected_nodes))

            missing_tools = sorted(set(expected_tools) - set(actual_tools))
            unexpected_tools = sorted(set(actual_tools) - set(expected_tools))

            node_path_match = not missing_nodes and not unexpected_nodes
            tool_selection_match = not missing_tools and not unexpected_tools

            expected_output = {
                "expected_nodes": expected_nodes,
                "expected_tool_nodes": expected_tools,
                "purpose": case.get("category", ""),
                "requirements": {
                    "requires_image": case.get("requires_image", False),
                    "requires_location": case.get("requires_location", False),
                },
            }

            actual_output = {
                "actual_executed_nodes": actual_nodes,
                "actual_tool_nodes": actual_tools,
                "missing_expected_nodes": missing_nodes,
                "unexpected_nodes": unexpected_nodes,
                "missing_expected_tools": missing_tools,
                "unexpected_tools": unexpected_tools,
                "final_answer": final_answer,
            }

            test_case = LLMTestCase(
                input=query,
                actual_output=json.dumps(actual_output, ensure_ascii=False),
                expected_output=json.dumps(expected_output, ensure_ascii=False),
            )

            tool_correctness_metric.measure(test_case)

            score = tool_correctness_metric.score
            reason = tool_correctness_metric.reason or ""

            judge_pass = score >= tool_correctness_metric.threshold

            status = "PASS" if judge_pass else "FAIL"

            print(f"Actual nodes: {actual_nodes}")
            print(f"Expected nodes: {expected_nodes}")
            print(f"Node path exact match: {node_path_match}")
            print(f"Tool selection exact match: {tool_selection_match}")
            print(f"Judge score: {score:.3f}")
            print(f"Judge result: {status}")
            print(f"Judge reason: {reason}")

            results.append({
                "test_id": test_id,
                "query": query,
                "expected_nodes": json.dumps(expected_nodes),
                "actual_nodes": json.dumps(actual_nodes),
                "expected_tool_nodes": json.dumps(expected_tools),
                "actual_tool_nodes": json.dumps(actual_tools),
                "node_path_match": node_path_match,
                "tool_selection_match": tool_selection_match,
                "judge_score": round(score, 4),
                "judge_pass": judge_pass,
                "judge_reason": reason,
                "final_answer": final_answer,
                "status": status,
                "error": "",
                "duration_seconds": round(duration, 3),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })

        except Exception as exc:
            duration = (datetime.now() - started).total_seconds()

            print(f"ERROR: {type(exc).__name__}: {exc}")

            results.append({
                "test_id": test_id,
                "query": query,
                "expected_nodes": json.dumps(case.get("expected_nodes", [])),
                "actual_nodes": "[]",
                "expected_tool_nodes": json.dumps(
                    case.get("expected_tool_nodes", [])
                ),
                "actual_tool_nodes": "[]",
                "node_path_match": False,
                "tool_selection_match": False,
                "judge_score": "",
                "judge_pass": False,
                "judge_reason": "",
                "final_answer": "",
                "status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
                "duration_seconds": round(duration, 3),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })

        atomic_write_csv(results)

    completed = [row for row in results if row["status"] in {"PASS", "FAIL"}]
    passed = sum(row["status"] == "PASS" for row in completed)
    failed = sum(row["status"] == "FAIL" for row in completed)
    errors = sum(row["status"] == "ERROR" for row in results)
    skipped = sum(row["status"] == "SKIPPED" for row in results)

    avg_score = (
        sum(float(row["judge_score"]) for row in completed) / len(completed)
        if completed else 0.0
    )

    print("\n" + "=" * 70)
    print("TOOL CORRECTNESS SUMMARY")
    print("=" * 70)
    print(f"Total dataset cases : {len(test_cases)}")
    print(f"Evaluated           : {len(completed)}")
    print(f"Passed by LLM judge : {passed}")
    print(f"Failed by LLM judge : {failed}")
    print(f"Errors              : {errors}")
    print(f"Skipped             : {skipped}")
    print(f"Average judge score : {avg_score:.3f}")
    print(f"CSV results         : {CSV_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
