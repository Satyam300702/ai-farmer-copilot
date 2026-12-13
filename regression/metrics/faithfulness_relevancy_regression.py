
import csv
import json
import uuid
import time

from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)
from deepeval.metrics.faithfulness import FaithfulnessTemplate
from deepeval.metrics.answer_relevancy import AnswerRelevancyTemplate
from deepeval.test_case import LLMTestCase

from agent.graph import graph
from regression.llm_judge import judge_model


# ============================================================
# ENVIRONMENT AND CONFIGURATION
# ============================================================

load_dotenv()

GOLDEN_PATH = Path(
    "deep_eval/golden_retrieval_crop_full_knowledge_base_v3.json"
)

RESULTS_DIR = Path("regression/results")
CSV_PATH = RESULTS_DIR / "faithfulness_relevancy_results2.csv"

THRESHOLD = 0.7

JUDGE_MODEL = judge_model.get_model_name()

PROMPT_VERSION = "prompt_v4"
FAITHFULNESS_RUBRIC_VERSION = "faithfulness_v2"
RELEVANCY_RUBRIC_VERSION = "answer_relevancy_v4"


# ============================================================
# CUSTOM FAITHFULNESS TEMPLATE
# ============================================================

class CustomFaithfulnessTemplate(FaithfulnessTemplate):

    @staticmethod
    def generate_claims(actual_output: str):
        return f"""
Return a valid JSON object only.

Extract factual claims from the answer.

The response must be valid JSON with this structure:
{{
    "claims": [
        "claim 1",
        "claim 2"
    ]
}}

Extract claims from the answer only.
Do not add information.
Do not include markdown or text outside the JSON object.

Answer:
{actual_output}

JSON:
"""

    @staticmethod
    def generate_verdicts(
        claims: str,
        retrieval_context: str,
    ):
        return f"""
Return a valid JSON object only.

Determine whether each claim is supported by the retrieved context.

The response must be valid JSON with this structure:
{{
    "verdicts": [
        {{
            "verdict": "yes",
            "reason": "The context supports the claim."
        }}
    ]
}}

Rules:
- Use only the retrieved context as evidence.
- The verdict must be exactly "yes" or "no".
- Each verdict object must contain only "verdict" and "reason".
- Do not include markdown or text outside the JSON object.

Claims:
{claims}

Retrieved context:
{retrieval_context}

JSON:
"""


# ============================================================
# CUSTOM ANSWER RELEVANCY TEMPLATE
# ============================================================

class CustomAnswerRelevancyTemplate(AnswerRelevancyTemplate):

    @staticmethod
    def generate_statements(actual_output: str):
        return f"""
Extract the meaningful statements from the answer that can be
evaluated for relevance to a user's question.

Return a valid JSON object only.
The response must contain the word JSON.

Required JSON structure:
{{
    "statements": [
        "statement 1",
        "statement 2"
    ]
}}

Rules:
- Extract statements from the answer only.
- Do not add new information.
- Do not judge factual correctness.
- Do not include markdown or text outside the JSON object.

Answer:
{actual_output}

JSON:
"""

    @staticmethod
    def generate_verdicts(input: str, statements: str):
        return f"""
Evaluate whether each statement is relevant to the user's question.

Return a valid JSON object only.
The response must contain the word JSON.

Required JSON structure:
{{
    "verdicts": [
        {{
            "verdict": "yes",
            "reason": "The statement addresses the question."
        }}
    ]
}}

Rules:
- Judge relevance, not factual correctness.
- Use exactly "yes" or "no" for each verdict.
- Each verdict object must contain only "verdict" and "reason".
- Do not include markdown or text outside the JSON object.

User question:
{input}

Statements:
{statements}

JSON:
"""

@staticmethod
def generate_reason(*args, **kwargs):
    return """
Return a valid JSON object only.

The JSON must follow this exact structure:
{
    "reason": "Explain briefly why the answer is relevant or irrelevant to the user's question."
}

Do not include Markdown, code fences, or any text outside the JSON object.
"""


# ============================================================
# METRICS
# ============================================================

faithfulness_metric = FaithfulnessMetric(
    threshold=THRESHOLD,
    model=judge_model,
    include_reason=True,
    async_mode=False,
    evaluation_template=CustomFaithfulnessTemplate,
)

answer_relevancy_metric = AnswerRelevancyMetric(
    threshold=THRESHOLD,
    model=judge_model,
    include_reason=True,
    async_mode=False,
    verbose_mode=True,
    evaluation_template=CustomAnswerRelevancyTemplate,
)


# ============================================================
# CSV SCHEMA
# ============================================================

FIELDNAMES = [
    "timestamp",
    "run_id",
    "record_index",
    "golden_id",
    "prompt_version",
    "faithfulness_rubric_version",
    "relevancy_rubric_version",
    "judge_model",
    "question",
    "actual_answer",
    "retrieval_context",
    "graph_latency_seconds",
    "faithfulness_score",
    "faithfulness_passed",
    "faithfulness_reason",
    "faithfulness_status",
    "relevancy_score",
    "relevancy_passed",
    "relevancy_reason",
    "relevancy_status",
    "status",
    "error",
]


# ============================================================
# HELPERS
# ============================================================

def normalize_context(context):
    """Convert the retrieved context into a list of strings."""

    if context is None:
        return []

    if isinstance(context, str):
        return [context.strip()] if context.strip() else []

    if not isinstance(context, (list, tuple)):
        context = [context]

    normalized = []

    for item in context:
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
    if not isinstance(result, dict):
        return ""

    for key in ("answer", "final_answer", "response", "output"):
        value = result.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def extract_context(result):
    if not isinstance(result, dict):
        return []

    for key in ("rag_context", "retrieval_context", "context"):
        value = result.get(key)

        if value is not None:
            context = normalize_context(value)

            if context:
                return context

    return []


def get_metric_result(metric):
    score = getattr(metric, "score", None)
    reason = getattr(metric, "reason", "")

    if score is None:
        return None, False, str(reason or "")

    score = float(score)

    return score, score >= THRESHOLD, str(reason or "")


def save_results(rows):
    """Atomically save current-run results to CSV."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = CSV_PATH.with_suffix(".tmp")

    with temp_path.open(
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

    temp_path.replace(CSV_PATH)


def load_dataset():
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {GOLDEN_PATH.resolve()}"
        )

    with GOLDEN_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        for key in ("questions", "goldens", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break

    if not isinstance(data, list) or not data:
        raise ValueError("Golden dataset must be a non-empty list.")

    return data


def empty_row(golden, index, run_id, error):
    """Create a CSV row if graph execution fails."""

    return {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "run_id": run_id,
        "record_index": index,
        "golden_id": golden.get("id", f"index_{index}"),
        "prompt_version": PROMPT_VERSION,
        "faithfulness_rubric_version": FAITHFULNESS_RUBRIC_VERSION,
        "relevancy_rubric_version": RELEVANCY_RUBRIC_VERSION,
        "judge_model": JUDGE_MODEL,
        "question": golden.get("query", ""),
        "actual_answer": "",
        "retrieval_context": "",
        "graph_latency_seconds": "",
        "faithfulness_score": "",
        "faithfulness_passed": "",
        "faithfulness_reason": "",
        "faithfulness_status": "NOT_RUN",
        "relevancy_score": "",
        "relevancy_passed": "",
        "relevancy_reason": "",
        "relevancy_status": "NOT_RUN",
        "status": "FAILED",
        "error": error,
    }


# ============================================================
# RUN GRAPH
# ============================================================

def run_farmer_graph(question, record_index):
    """Run the existing LangGraph and measure its latency."""

    config = {
        "configurable": {
            "thread_id": (
                f"regression_faithfulness_{record_index}_{uuid.uuid4()}"
            )
        }
    }

    start = time.perf_counter()

    result = graph.invoke(
        {
            "user_input": question,
            "messages": [],
        },
        config=config,
    )

    latency = time.perf_counter() - start

    if not isinstance(result, dict):
        raise TypeError(
            f"Expected graph state dictionary, got {type(result).__name__}"
        )

    answer = extract_answer(result)
    context = extract_context(result)

    if not answer:
        raise ValueError(
            "Graph returned no answer. Check extract_answer()."
        )

    return answer, context, latency


# ============================================================
# EVALUATE ONE RECORD
# ============================================================

def evaluate_record(golden, index, run_id):
    question = golden.get("query", "")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Golden record has no valid 'query'.")

    question = question.strip()
    golden_id = golden.get("id", f"index_{index}")

    print("\n" + "=" * 70)
    print(f"Question {index + 1}")
    print(f"Golden ID: {golden_id}")
    print(f"Question: {question}")

    answer, context, latency = run_farmer_graph(question, index)

    print(f"\nGraph latency: {latency:.2f} seconds")
    print("\nGenerated answer:")
    print(answer)
    print(f"\nRetrieved context chunks: {len(context)}")

    row = {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "run_id": run_id,
        "record_index": index,
        "golden_id": golden_id,
        "prompt_version": PROMPT_VERSION,
        "faithfulness_rubric_version": FAITHFULNESS_RUBRIC_VERSION,
        "relevancy_rubric_version": RELEVANCY_RUBRIC_VERSION,
        "judge_model": JUDGE_MODEL,
        "question": question,
        "actual_answer": answer,
        "retrieval_context": json.dumps(
            context,
            ensure_ascii=False,
        ),
        "graph_latency_seconds": round(latency, 3),
        "faithfulness_score": "",
        "faithfulness_passed": "",
        "faithfulness_reason": "",
        "faithfulness_status": "NOT_RUN",
        "relevancy_score": "",
        "relevancy_passed": "",
        "relevancy_reason": "",
        "relevancy_status": "NOT_RUN",
        "status": "SUCCESS",
        "error": "",
    }

    test_case = LLMTestCase(
        input=question,
        actual_output=answer,
        retrieval_context=context,
    )

    errors = []

    # --------------------------------------------------------
    # METRIC 1: FAITHFULNESS
    # --------------------------------------------------------

    if context:
        try:
            print("\nEvaluating faithfulness...")

            faithfulness_metric.measure(test_case)

            score, passed, reason = get_metric_result(
                faithfulness_metric
            )

            if score is None:
                raise ValueError("Faithfulness returned no score.")

            row.update({
                "faithfulness_score": score,
                "faithfulness_passed": passed,
                "faithfulness_reason": reason,
                "faithfulness_status": "SUCCESS",
            })

            print(f"Faithfulness score: {score:.4f}")
            print(f"Faithfulness passed: {passed}")

        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"

            row["faithfulness_status"] = "FAILED"
            row["faithfulness_reason"] = message
            errors.append(f"Faithfulness: {message}")

            print(f"Faithfulness evaluation failed: {message}")

    else:
        message = "No retrieval context; faithfulness cannot be evaluated."

        row["faithfulness_status"] = "NO_CONTEXT"
        row["faithfulness_reason"] = message
        errors.append(f"Faithfulness: {message}")

        print(message)

    # --------------------------------------------------------
    # METRIC 2: ANSWER RELEVANCY
    # --------------------------------------------------------

    try:
        print("\nEvaluating answer relevancy...")

        answer_relevancy_metric.measure(test_case)

        score, passed, reason = get_metric_result(
            answer_relevancy_metric
        )

        if score is None:
            raise ValueError("Answer Relevancy returned no score.")

        row.update({
            "relevancy_score": score,
            "relevancy_passed": passed,
            "relevancy_reason": reason,
            "relevancy_status": "SUCCESS",
        })

        print(f"Answer relevancy score: {score:.4f}")
        print(f"Answer relevancy passed: {passed}")

    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"

        row["relevancy_status"] = "FAILED"
        row["relevancy_reason"] = message
        errors.append(f"Answer Relevancy: {message}")

        print(f"Answer Relevancy evaluation failed: {message}")

    if errors:
        row["status"] = (
            "PARTIAL"
            if (
                row["faithfulness_status"] == "SUCCESS"
                or row["relevancy_status"] == "SUCCESS"
            )
            else "FAILED"
        )
        row["error"] = " | ".join(errors)

    return row


# ============================================================
# MAIN
# ============================================================

def main():
    dataset = load_dataset()
    run_id = str(uuid.uuid4())

    # Start a fresh CSV for this run.
    all_rows = []
    save_results(all_rows)

    total = len(dataset)
    failed_count = 0

    print("\n" + "=" * 70)
    print("AI FARMER COPILOT - FAITHFULNESS + ANSWER RELEVANCY")
    print("=" * 70)
    print(f"Dataset records: {total}")
    print(f"Judge model: {JUDGE_MODEL}")
    print(f"Threshold: {THRESHOLD}")
    print(f"Run ID: {run_id}")
    print(f"CSV: {CSV_PATH.resolve()}")
    print("=" * 70)

    for index, golden in enumerate(dataset):
        print(f"\nProcessing {index + 1}/{total}")

        try:
            row = evaluate_record(golden, index, run_id)

        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"Record failed: {message}")

            row = empty_row(golden, index, run_id, message)

        if row["status"] != "SUCCESS":
            failed_count += 1

        # Save after every record. No intentional delay.
        all_rows.append(row)
        save_results(all_rows)

        print(f"Saved CSV progress: {index + 1}/{total}")

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL REGRESSION SUMMARY")
    print("=" * 70)

    print(f"Total records: {total}")
    print(f"Records with metric errors: {failed_count}")

    for label, score_key, passed_key in [
        ("Faithfulness", "faithfulness_score", "faithfulness_passed"),
        ("Answer Relevancy", "relevancy_score", "relevancy_passed"),
    ]:
        scored_rows = [
            row for row in all_rows
            if row[score_key] != ""
        ]

        if scored_rows:
            scores = [
                float(row[score_key])
                for row in scored_rows
            ]

            pass_count = sum(
                row[passed_key] is True
                for row in scored_rows
            )

            print(f"\n{label}:")
            print(f"  Scored records: {len(scored_rows)}")
            print(f"  Average score: {sum(scores) / len(scores):.4f}")
            print(f"  Passed: {pass_count}/{len(scored_rows)}")
            print(
                f"  Pass rate: "
                f"{100 * pass_count / len(scored_rows):.2f}%"
            )
        else:
            print(f"\n{label}: no successful scores.")

    print(f"\nCSV saved: {CSV_PATH.resolve()}")
    print("=" * 70)

    if failed_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
