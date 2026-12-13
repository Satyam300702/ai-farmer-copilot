import csv
import json
import sys
import uuid

from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from agent.graph import graph
from regression.llm_judge import judge_model


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()


# ============================================================
# FILES AND CONFIGURATION
# ============================================================

GOLDEN_PATH = Path(
    "deep_eval/golden_retrieval_crop_full_knowledge_base_v3.json"
)

RESULTS_DIR = Path("regression/results")
RESULTS_FILE = RESULTS_DIR / "quality_results.csv"

JUDGE_MODEL = judge_model.get_model_name()

PROMPT_VERSION = "prompt_v2"
CORRECTNESS_RUBRIC_VERSION = "correctness_v3"
COMPLETENESS_RUBRIC_VERSION = "completeness_v3"

METRIC_THRESHOLD = 0.7


# ============================================================
# CSV COLUMNS
# ============================================================

FIELDNAMES = [
    "timestamp",
    "run_id",
    "record_index",
    "golden_id",
    "prompt_version",
    "correctness_rubric_version",
    "completeness_rubric_version",
    "judge_model",
    "question",
    "expected_answer",
    "actual_answer",
    "rag_context",
    "correctness_score",
    "correctness_passed",
    "correctness_reason",
    "completeness_score",
    "completeness_passed",
    "completeness_reason",
    "status",
    "error",
]


# ============================================================
# METRIC 1: ANSWER CORRECTNESS
# ============================================================

correctness_metric = GEval(
    name="Answer Correctness",

    criteria=(
        "Evaluate the factual correctness of the actual answer "
        "with respect to the user's specific agricultural question.\n\n"

        "Use the expected answer as a reference for important facts "
        "and the retrieval context as evidence for agricultural claims.\n\n"

        "Apply these rules:\n"
        "1. Identify exactly what the user is asking.\n"
        "2. Check whether relevant factual claims are accurate and "
        "consistent with the available evidence.\n"
        "3. Penalize incorrect facts, contradictions, misleading "
        "statements, and unsupported agricultural claims.\n"
        "4. Do not penalize correct paraphrases, different languages, "
        "or harmless differences in presentation.\n"
        "5. Evaluate missing information under completeness rather "
        "than automatically treating every omission as an error.\n"
        "6. Do not reward an answer merely because it is long.\n"
        "7. If the evidence is insufficient to verify a claim, "
        "account for that limitation rather than assuming it is true.\n\n"

        "Assign a score from 0 to 1. A score of 1 means the answer "
        "is factually correct and has no material factual errors. "
        "A score of 0 means it is fundamentally incorrect or "
        "misleading. Use intermediate scores for partial correctness."
    ),

    evaluation_steps=[
        "Identify the precise information requested by the question.",
        "Compare the actual answer with the expected answer and "
        "available retrieval context.",
        "Identify factual errors, contradictions, misleading claims, "
        "and claims lacking adequate contextual support.",
        "Ignore harmless wording differences and unrelated details.",
        "Assign a score from 0 to 1 based on factual correctness."
    ],

    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
        LLMTestCaseParams.RETRIEVAL_CONTEXT,
    ],

    threshold=METRIC_THRESHOLD,
    model=judge_model,
    async_mode=False,
)


# ============================================================
# METRIC 2: ANSWER COMPLETENESS
# ============================================================

completeness_metric = GEval(
    name="Answer Completeness",

    criteria=(
        "Evaluate how completely the actual answer addresses "
        "the user's specific agricultural question.\n\n"

        "Use the expected answer as a reference for important "
        "information, but do not require every sentence or detail "
        "if it is unnecessary for answering the question.\n\n"

        "Apply these rules:\n"
        "1. Identify the distinct information requirements implied "
        "by the user's question.\n"
        "2. Check whether the answer covers each important "
        "requirement accurately and sufficiently.\n"
        "3. Give credit for correct equivalent wording and "
        "reasonable paraphrases.\n"
        "4. Do not penalize omissions of unrelated information.\n"
        "5. Penalize missing essential facts, incomplete instructions, "
        "and unanswered parts of multi-part questions.\n"
        "6. Do not reward repetition or irrelevant extra information.\n"
        "7. Use the retrieval context to understand available facts, "
        "but do not require the answer to repeat every detail.\n\n"

        "Assign a score from 0 to 1. A score of 1 means all important "
        "information required by the question is covered. A score "
        "of 0 means virtually none of the necessary information "
        "is provided. Use intermediate scores for partial coverage."
    ),

    evaluation_steps=[
        "Identify the question and its distinct information requirements.",
        "Use the expected answer to identify important relevant facts.",
        "Compare those requirements with the actual answer, allowing "
        "accurate paraphrases.",
        "Identify essential omissions and ignore unrelated details.",
        "Assign a score from 0 to 1 based on relevant information covered."
    ],

    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
        LLMTestCaseParams.RETRIEVAL_CONTEXT,
    ],

    threshold=METRIC_THRESHOLD,
    model=judge_model,
    async_mode=False,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_context(raw_context):
    """Convert context strings, lists, or Document objects to strings."""

    if raw_context is None:
        return []

    if isinstance(raw_context, str):
        return [raw_context.strip()] if raw_context.strip() else []

    if not isinstance(raw_context, (list, tuple)):
        raw_context = [raw_context]

    normalized = []

    for item in raw_context:
        if item is None:
            continue

        if isinstance(item, str):
            text = item.strip()

        elif hasattr(item, "page_content"):
            text = str(item.page_content).strip()

        else:
            text = str(item).strip()

        if text:
            normalized.append(text)

    return normalized


def extract_answer(result):
    """Extract the generated answer from the graph state."""

    if not isinstance(result, dict):
        return ""

    for key in (
        "answer",
        "final_answer",
        "response",
        "output",
    ):
        value = result.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def extract_context(result):
    """Extract the context used by the RAG pipeline."""

    if not isinstance(result, dict):
        return []

    for key in (
        "rag_context",
        "retrieval_context",
        "context",
    ):
        value = result.get(key)

        if value is not None:
            context = normalize_context(value)

            if context:
                return context

    return []


def get_score(metric):
    score = getattr(metric, "score", None)

    if score is None:
        return None

    return float(score)


def get_reason(metric):
    reason = getattr(metric, "reason", "")
    return str(reason) if reason is not None else ""


def score_passed(score):
    return score is not None and score >= METRIC_THRESHOLD


def save_results(rows):
    """
    Save the current run's results atomically.

    Each call writes all rows collected so far to a temporary file
    and replaces the previous CSV. This preserves progress while
    keeping old runs from mixing with the current run.
    """

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    temp_file = RESULTS_FILE.with_suffix(".tmp")

    with temp_file.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

        file.flush()

    temp_file.replace(RESULTS_FILE)


def load_golden_dataset():
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {GOLDEN_PATH.resolve()}"
        )

    with GOLDEN_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        for key in ("questions", "goldens", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break

    if not isinstance(data, list) or not data:
        raise ValueError(
            "Golden dataset must contain a non-empty list of records."
        )

    return data


# ============================================================
# EVALUATE ONE RECORD
# ============================================================

def evaluate_record(golden, record_index, run_id):
    question = golden.get("query", "")
    expected_answer = golden.get("ideal_answer", "")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Missing or invalid 'query' in golden record.")

    if not isinstance(expected_answer, str) or not expected_answer.strip():
        raise ValueError(
            "Missing or invalid 'ideal_answer' in golden record."
        )

    question = question.strip()
    expected_answer = expected_answer.strip()

    golden_id = golden.get("id", f"index_{record_index}")

    print("\n" + "-" * 70)
    print(f"Record index: {record_index}")
    print(f"Golden ID: {golden_id}")
    print(f"Question: {question}")

    # Run the existing graph without modifying its implementation.
    result = graph.invoke(
        {
            "user_input": question,
            "messages": [],
        },
        config={
            "configurable": {
                "thread_id": str(uuid.uuid4()),
            }
        },
    )

    actual_answer = extract_answer(result)
    rag_context = extract_context(result)

    if not actual_answer:
        raise ValueError(
            "Graph returned an empty answer. Check extract_answer()."
        )

    if not rag_context:
        raise ValueError(
            "Graph returned empty RAG context. Check extract_context()."
        )

    print("\nActual answer:")
    print(actual_answer)
    print(f"\nRetrieved context chunks: {len(rag_context)}")

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=expected_answer,
        retrieval_context=rag_context,
    )

    # Evaluate correctness independently.
    print("\nEvaluating answer correctness...")
    correctness_metric.measure(test_case)

    correctness_score = get_score(correctness_metric)
    correctness_reason = get_reason(correctness_metric)

    if correctness_score is None:
        raise ValueError("Correctness metric returned no score.")

    # Evaluate completeness independently.
    print("Evaluating answer completeness...")
    completeness_metric.measure(test_case)

    completeness_score = get_score(completeness_metric)
    completeness_reason = get_reason(completeness_metric)

    if completeness_score is None:
        raise ValueError("Completeness metric returned no score.")

    row = {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "run_id": run_id,
        "record_index": record_index,
        "golden_id": golden_id,
        "prompt_version": PROMPT_VERSION,
        "correctness_rubric_version": CORRECTNESS_RUBRIC_VERSION,
        "completeness_rubric_version": COMPLETENESS_RUBRIC_VERSION,
        "judge_model": JUDGE_MODEL,
        "question": question,
        "expected_answer": expected_answer,
        "actual_answer": actual_answer,
        "rag_context": json.dumps(
            rag_context,
            ensure_ascii=False,
        ),
        "correctness_score": correctness_score,
        "correctness_passed": score_passed(correctness_score),
        "correctness_reason": correctness_reason,
        "completeness_score": completeness_score,
        "completeness_passed": score_passed(completeness_score),
        "completeness_reason": completeness_reason,
        "status": "SUCCESS",
        "error": "",
    }

    print(f"\nCorrectness score: {correctness_score:.4f}")
    print(f"Correctness passed: {row['correctness_passed']}")
    print(f"Completeness score: {completeness_score:.4f}")
    print(f"Completeness passed: {row['completeness_passed']}")

    return row


# ============================================================
# FAILED RECORD
# ============================================================

def create_failed_row(golden, record_index, run_id, error_message):
    return {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "run_id": run_id,
        "record_index": record_index,
        "golden_id": golden.get("id", f"index_{record_index}"),
        "prompt_version": PROMPT_VERSION,
        "correctness_rubric_version": CORRECTNESS_RUBRIC_VERSION,
        "completeness_rubric_version": COMPLETENESS_RUBRIC_VERSION,
        "judge_model": JUDGE_MODEL,
        "question": golden.get("query", ""),
        "expected_answer": golden.get("ideal_answer", ""),
        "actual_answer": "",
        "rag_context": "",
        "correctness_score": "",
        "correctness_passed": "",
        "correctness_reason": "",
        "completeness_score": "",
        "completeness_passed": "",
        "completeness_reason": "",
        "status": "FAILED",
        "error": error_message,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    golden_data = load_golden_dataset()
    run_id = str(uuid.uuid4())

    # Start a fresh result file for this run.
    all_rows = []
    save_results(all_rows)

    total = len(golden_data)
    successful_rows = []
    failed_records = []

    print("\n" + "=" * 70)
    print("AI FARMER COPILOT - QUALITY REGRESSION")
    print("=" * 70)
    print(f"Dataset records: {total}")
    print(f"Judge model: {JUDGE_MODEL}")
    print(f"Threshold: {METRIC_THRESHOLD}")
    print(f"Run ID: {run_id}")
    print(f"Results file: {RESULTS_FILE.resolve()}")
    print("=" * 70)

    # Every dataset record is evaluated on every run.
    for position, golden in enumerate(golden_data, start=1):
        record_index = position - 1

        print(f"\nPROCESSING QUESTION {position}/{total}")

        try:
            row = evaluate_record(
                golden=golden,
                record_index=record_index,
                run_id=run_id,
            )
            successful_rows.append(row)

        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"

            print("\nEVALUATION FAILED")
            print(f"Record index: {record_index}")
            print(f"Error: {error_message}")

            failed_records.append((record_index, error_message))

            row = create_failed_row(
                golden=golden,
                record_index=record_index,
                run_id=run_id,
                error_message=error_message,
            )

        # Save after EVERY record, including failures.
        all_rows.append(row)

        try:
            save_results(all_rows)
            print(f"Progress saved: {position}/{total}")
        except Exception as save_exc:
            print(f"ERROR saving results: {save_exc}")
            raise

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("QUALITY REGRESSION SUMMARY")
    print("=" * 70)

    print(f"Total records: {total}")
    print(f"Successful evaluations: {len(successful_rows)}")
    print(f"Failed evaluations: {len(failed_records)}")

    if successful_rows:
        correctness_scores = [
            row["correctness_score"] for row in successful_rows
        ]
        completeness_scores = [
            row["completeness_score"] for row in successful_rows
        ]

        correctness_pass_count = sum(
            row["correctness_passed"] for row in successful_rows
        )
        completeness_pass_count = sum(
            row["completeness_passed"] for row in successful_rows
        )

        count = len(successful_rows)

        print(
            "Average correctness:",
            f"{sum(correctness_scores) / count:.4f}",
        )
        print(
            "Average completeness:",
            f"{sum(completeness_scores) / count:.4f}",
        )
        print(
            "Correctness pass rate:",
            f"{100 * correctness_pass_count / count:.2f}%",
        )
        print(
            "Completeness pass rate:",
            f"{100 * completeness_pass_count / count:.2f}%",
        )

    if failed_records:
        print("\nFailed records:")
        for index, error in failed_records:
            print(f"Index {index}: {error}")

    print(f"\nResults saved to: {RESULTS_FILE.resolve()}")
    print("=" * 70)

    if failed_records:
        sys.exit(1)


if __name__ == "__main__":
    main()