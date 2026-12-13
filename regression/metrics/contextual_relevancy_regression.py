
import csv
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from deepeval.metrics import ContextualRelevancyMetric
from deepeval.metrics.contextual_relevancy import (
    ContextualRelevancyTemplate,
)
from deepeval.test_case import LLMTestCase

from rag.retrive import retrieve_documents
from regression.llm_judge import judge_model


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GOLDEN_PATH = (
    PROJECT_ROOT
    / "deep_eval"
    / "golden_retrieval_crop_full_knowledge_base_v3.json"
)

RESULTS_DIR = PROJECT_ROOT / "regression" / "results"

CSV_PATH = RESULTS_DIR / "contextual_relevancy_results.csv"
TEMP_CSV_PATH = RESULTS_DIR / "contextual_relevancy_results.tmp"

THRESHOLD = 0.7

# None = run all records.
# Use 1 for a one-record test.
LIMIT = None


# --------------------------------------------------
# CUSTOM CONTEXTUAL RELEVANCY TEMPLATE
# --------------------------------------------------

class CustomContextualRelevancyTemplate(
    ContextualRelevancyTemplate
):

    @staticmethod
    def generate_verdicts(input: str, context: str):
        return f"""
Return a valid JSON object only.

Determine whether each statement in the retrieved context
is relevant to the user's input.

Required JSON structure:
{{
    "verdicts": [
        {{
            "statement": "A statement from the context",
            "verdict": "yes",
            "reason": "Explain why the statement is relevant."
        }}
    ]
}}

Rules:
- Judge relevance to the user's input, not factual correctness.
- Use statements from the retrieved context.
- The verdict must be exactly "yes" or "no".
- Every verdict must contain "statement", "verdict", and "reason".
- Do not include markdown or text outside the JSON object.

User input:
{input}

Retrieved context:
{context}

JSON:
"""


# --------------------------------------------------
# DEEPEVAL METRIC
# --------------------------------------------------

contextual_relevancy = ContextualRelevancyMetric(
    threshold=THRESHOLD,
    model=judge_model,
    include_reason=True,
    async_mode=False,
    evaluation_template=CustomContextualRelevancyTemplate,
)


# --------------------------------------------------
# CSV HELPERS
# --------------------------------------------------

FIELDNAMES = [
    "id",
    "query",
    "crop",
    "category",
    "retrieved_document_count",
    "context_relevancy_score",
    "threshold",
    "passed",
    "retrieval_latency_seconds",
    "evaluation_latency_seconds",
    "reason",
    "error",
]


def save_results(rows):
    """Save results atomically after every record."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        TEMP_CSV_PATH,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    TEMP_CSV_PATH.replace(CSV_PATH)


# --------------------------------------------------
# LOAD GOLDEN DATASET
# --------------------------------------------------

with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
    goldens = json.load(file)

if isinstance(goldens, dict):
    goldens = goldens.get(
        "data",
        goldens.get("records", []),
    )

if not isinstance(goldens, list):
    raise ValueError(
        "Golden dataset must contain a list of records."
    )

if LIMIT is not None:
    goldens = goldens[:LIMIT]

print(f"Total records: {len(goldens)}")
print(f"Threshold: {THRESHOLD}")
print(f"Judge model: {type(judge_model).__name__}")
print(f"CSV output: {CSV_PATH}")


# --------------------------------------------------
# RUN CONTEXTUAL RELEVANCY REGRESSION
# --------------------------------------------------

results = []

for index, golden in enumerate(goldens, start=1):

    query = str(golden.get("query", "")).strip()
    record_id = golden.get("id", index)

    crop = golden.get("crop")
    category = golden.get("category")

    document_count = 0
    score = None
    passed = None
    reason = ""
    error = ""

    retrieval_latency = None
    evaluation_latency = None

    print("\n" + "=" * 70)
    print(f"Record: {index}/{len(goldens)}")
    print(f"ID: {record_id}")
    print(f"Question: {query}")

    try:
        if not query:
            raise ValueError(
                "The golden dataset record has an empty query."
            )

        # 1. Retrieve documents from the existing RAG retriever.
        start_time = time.perf_counter()

        docs = retrieve_documents(
            question=query,
            crop=crop,
            category=category,
            topic=None,
            disease=None,
        )

        retrieval_latency = round(
            time.perf_counter() - start_time,
            4,
        )

        # 2. Extract retrieved document content.
        retrieval_context = [
            doc.page_content.strip()
            for doc in docs
            if doc.page_content
            and doc.page_content.strip()
        ]

        document_count = len(retrieval_context)

        print(f"Retrieved documents: {document_count}")

        if not retrieval_context:
            # No retrieved context means the retrieval stage
            # supplied no evidence relevant to evaluate.
            score = 0.0
            passed = False
            reason = "No usable documents were retrieved."

            print("Contextual relevancy: 0.0000")
            print("Status: FAIL")

        else:
            # 3. Build the DeepEval test case.
            # Contextual relevancy compares input with
            # retrieval_context; a generated answer is not needed.
            test_case = LLMTestCase(
                input=query,
                actual_output=(
                    "Contextual relevancy evaluation."
                ),
                retrieval_context=retrieval_context,
            )

            # 4. Evaluate using YOUR existing routed judge_model.
            start_time = time.perf_counter()

            contextual_relevancy.measure(test_case)

            evaluation_latency = round(
                time.perf_counter() - start_time,
                4,
            )

            score = float(contextual_relevancy.score)
            reason = str(contextual_relevancy.reason or "")

            # Higher contextual relevancy is better.
            passed = score >= THRESHOLD

            print(
                f"Retrieval latency: "
                f"{retrieval_latency} seconds"
            )
            print(
                f"Evaluation latency: "
                f"{evaluation_latency} seconds"
            )
            print(f"Contextual relevancy: {score:.4f}")
            print(f"Threshold: {THRESHOLD}")
            print(f"Reason: {reason}")
            print(
                f"Status: {'PASS' if passed else 'FAIL'}"
            )

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"ERROR: {error}")

    # 5. Save this record, including errors.
    results.append(
        {
            "id": record_id,
            "query": query,
            "crop": crop,
            "category": category,
            "retrieved_document_count": document_count,
            "context_relevancy_score": score,
            "threshold": THRESHOLD,
            "passed": passed,
            "retrieval_latency_seconds": retrieval_latency,
            "evaluation_latency_seconds": evaluation_latency,
            "reason": reason,
            "error": error,
        }
    )

    # 6. Persist progress immediately.
    save_results(results)

    print(
        f"Progress saved: {index}/{len(goldens)}"
    )


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

evaluated = [
    row for row in results
    if row["context_relevancy_score"] is not None
]

passed_count = sum(
    row["passed"] is True for row in evaluated
)

failed_count = sum(
    row["passed"] is False for row in evaluated
)

error_count = sum(
    bool(row["error"]) for row in results
)

print("\n" + "=" * 70)
print("CONTEXTUAL RELEVANCY REGRESSION SUMMARY")
print("=" * 70)

print(f"Total records: {len(goldens)}")
print(f"Evaluated records: {len(evaluated)}")
print(f"Passed: {passed_count}")
print(f"Failed: {failed_count}")
print(f"Errors: {error_count}")

if evaluated:
    average_score = sum(
        row["context_relevancy_score"]
        for row in evaluated
    ) / len(evaluated)

    print(
        f"Average contextual relevancy: "
        f"{average_score:.4f}"
    )

print(f"CSV saved at: {CSV_PATH}")
