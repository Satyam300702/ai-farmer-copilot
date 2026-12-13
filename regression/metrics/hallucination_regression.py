
import csv
import json
import time
import uuid
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from dotenv import load_dotenv
from deepeval.metrics import HallucinationMetric
from deepeval.test_case import LLMTestCase

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from rag.retrive import retrieve_documents
from agent.graph import graph
from regression.llm_judge import judge_model


GOLDEN_PATH = (
    PROJECT_ROOT
    / "deep_eval"
    / "golden_retrieval_crop_full_knowledge_base_v3.json"
)

RESULTS_DIR = PROJECT_ROOT / "regression" / "results"
RESULTS_PATH = RESULTS_DIR / "hallucination_results2.csv"

# Lower hallucination scores are better.
THRESHOLD = 0.3

# Use 3 records for initial testing.
# Set to None to run the entire golden dataset.
LIMIT = None


# --------------------------------------------------
# 2. Initialize metric with existing rotated judge
# --------------------------------------------------

hallucination_metric = HallucinationMetric(
    threshold=THRESHOLD,
    model=judge_model,
    include_reason=True,
    async_mode=False,
)


# --------------------------------------------------
# 3. CSV configuration
# --------------------------------------------------

CSV_FIELDS = [
    "id",
    "query",
    "crop",
    "category",
    "retrieved_chunks",
    "actual_output",
    "hallucination_score",
    "passed",
    "reason",
    "retrieval_latency_seconds",
    "generation_latency_seconds",
    "evaluation_latency_seconds",
    "overall_status",
    "error",
]


def save_results(rows):
    """Save progress safely after each record."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    temp_path = RESULTS_PATH.with_suffix(".tmp")

    with open(
        temp_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    temp_path.replace(RESULTS_PATH)


# --------------------------------------------------
# 4. Extract answer from graph result
# --------------------------------------------------

def extract_answer(result):
    """
    Extract a generated answer from common LangGraph result formats.
    Adjust this function if your graph uses a different output key.
    """
    if isinstance(result, str):
        return result.strip()

    if isinstance(result, dict):
        # Prefer explicit answer fields.
        for key in ("final_answer", "answer", "response", "output"):
            value = result.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

        # Some graphs return messages rather than an answer field.
        messages = result.get("messages", [])

        if isinstance(messages, list):
            for message in reversed(messages):
                if isinstance(message, dict):
                    role = message.get("type") or message.get("role")
                    content = message.get("content", "")

                    if (
                        role in ("ai", "assistant", "AIMessage")
                        and isinstance(content, str)
                        and content.strip()
                    ):
                        return content.strip()

                else:
                    message_type = getattr(message, "type", "")
                    content = getattr(message, "content", "")

                    if (
                        message_type == "ai"
                        and isinstance(content, str)
                        and content.strip()
                    ):
                        return content.strip()

    raise ValueError(
        "Could not extract the generated answer from graph output. "
        "Inspect graph_result and update extract_answer() "
        "to match your graph's output structure."
    )


# --------------------------------------------------
# 5. Load golden dataset
# --------------------------------------------------

if not GOLDEN_PATH.exists():
    raise FileNotFoundError(
        f"Golden dataset not found: {GOLDEN_PATH}"
    )

with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
    goldens = json.load(file)

if not isinstance(goldens, list):
    raise ValueError("Golden dataset must contain a JSON list.")

if LIMIT is not None:
    goldens = goldens[:LIMIT]

if not goldens:
    raise ValueError("No golden records found.")

print("=" * 70)
print("HALLUCINATION REGRESSION TEST")
print("=" * 70)
print(f"Dataset   : {GOLDEN_PATH}")
print(f"Test count: {len(goldens)}")
print(f"Threshold : {THRESHOLD}")
print(f"Judge     : Existing llm_rotation judge_model")
print(f"CSV       : {RESULTS_PATH}")
print("=" * 70)


# --------------------------------------------------
# 6. Run regression tests
# --------------------------------------------------

results = []

for index, golden in enumerate(goldens, start=1):
    record_id = golden.get("id", f"record_{index}")
    query = golden.get("query", "")
    crop = golden.get("crop")
    category = golden.get("category")
    disease = golden.get("disease")

    row = {
        "id": record_id,
        "query": query,
        "crop": crop or "",
        "category": category or "",
        "retrieved_chunks": 0,
        "actual_output": "",
        "hallucination_score": "",
        "passed": "",
        "reason": "",
        "retrieval_latency_seconds": "",
        "generation_latency_seconds": "",
        "evaluation_latency_seconds": "",
        "overall_status": "ERROR",
        "error": "",
    }

    print(f"\n{'=' * 70}")
    print(f"Test {index}/{len(goldens)}: {record_id}")
    print(f"Query: {query}")
    print(f"Crop: {crop} | Category: {category}")

    try:
        if not query:
            raise ValueError("Golden record has no query.")

        # ------------------------------------------
        # A. Retrieve context for evaluation
        # ------------------------------------------

        start = time.perf_counter()

        documents = retrieve_documents(
            question=query,
            crop=crop,
            category=category,
            topic=None,
            disease=disease,
        )

        retrieval_latency = time.perf_counter() - start

        retrieval_context = [
            doc.page_content.strip()
            for doc in (documents or [])
            if getattr(doc, "page_content", None)
            and doc.page_content.strip()
        ]

        row["retrieved_chunks"] = len(retrieval_context)
        row["retrieval_latency_seconds"] = round(
            retrieval_latency, 4
        )

        print(f"Retrieved chunks: {len(retrieval_context)}")

        if not retrieval_context:
            raise ValueError(
                "No usable retrieval context. "
                "Hallucination cannot be evaluated reliably."
            )

        # ------------------------------------------
        # B. Generate answer using actual LangGraph
        # ------------------------------------------

        start = time.perf_counter()

        graph_result = graph.invoke(
            {
                "user_input": query,
                "messages": [],
            },
            config={
                "configurable": {
                    "thread_id": (
                        f"hallucination-{record_id}-{uuid.uuid4()}"
                    )
                }
            },
        )

        generation_latency = time.perf_counter() - start

        actual_output = extract_answer(graph_result)

        row["actual_output"] = actual_output
        row["generation_latency_seconds"] = round(
            generation_latency, 4
        )

        print(f"Generated answer: {actual_output}")
        print(f"Generation time: {generation_latency:.2f}s")

        # ------------------------------------------
        # C. Build DeepEval test case
        # ------------------------------------------

        test_case = LLMTestCase(
            input=query,
            actual_output=actual_output,
            context=retrieval_context,
        )

        # ------------------------------------------
        # D. Evaluate hallucination
        # ------------------------------------------

        start = time.perf_counter()

        hallucination_metric.measure(test_case)

        evaluation_latency = time.perf_counter() - start

        score = float(hallucination_metric.score)
        reason = str(hallucination_metric.reason or "")

        # Lower hallucination score is better.
        passed = score <= THRESHOLD

        row["hallucination_score"] = round(score, 4)
        row["passed"] = passed
        row["reason"] = reason
        row["evaluation_latency_seconds"] = round(
            evaluation_latency, 4
        )
        row["overall_status"] = "PASS" if passed else "FAIL"

        print(f"\nHallucination score: {score:.4f}")
        print(f"Threshold: {THRESHOLD}")
        print(f"Status: {row['overall_status']}")
        print(f"Reason: {reason}")
        print(f"Evaluation time: {evaluation_latency:.2f}s")

    except Exception as error:
        row["overall_status"] = "ERROR"
        row["error"] = str(error)
        print(f"ERROR: {error}")

    # Save after every record.
    results.append(row)
    save_results(results)

    print(f"Progress saved: {index}/{len(goldens)}")
    print(f"Results file: {RESULTS_PATH}")


# --------------------------------------------------
# 7. Final summary
# --------------------------------------------------

total = len(results)
passed_count = sum(
    row["overall_status"] == "PASS" for row in results
)
failed_count = sum(
    row["overall_status"] == "FAIL" for row in results
)
error_count = sum(
    row["overall_status"] == "ERROR" for row in results
)

scores = [
    float(row["hallucination_score"])
    for row in results
    if row["hallucination_score"] != ""
]

print("\n" + "=" * 70)
print("FINAL HALLUCINATION REGRESSION SUMMARY")
print("=" * 70)
print(f"Total records : {total}")
print(f"PASS          : {passed_count}")
print(f"FAIL          : {failed_count}")
print(f"ERROR         : {error_count}")

if scores:
    print(
        f"Average hallucination score: "
        f"{sum(scores) / len(scores):.4f}"
    )

print(f"CSV results: {RESULTS_PATH}")
print("=" * 70)
