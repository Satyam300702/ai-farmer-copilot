import argparse
import asyncio
import csv
import json
import os
import uuid

from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI
from pydantic import BaseModel

from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

# IMPORTANT:
# Agar tumhara graph kisi doosre module mein hai,
# to is import ko apne actual project path ke according change karna.
from agent.graph import graph


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY missing. Check your .env file."
    )


# ============================================================
# FILES AND CONFIGURATION
# ============================================================

GOLDEN_PATH = Path(
    "deep_eval/golden_retrieval_crop_full_knowledge_base_v3.json"
)

RESULTS_DIR = Path("deep_eval/results")

RESULTS_FILE = RESULTS_DIR / "geval_results_v5.csv"

JUDGE_MODEL = "openai/gpt-oss-120b"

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
# GROQ JUDGE MODEL
# ============================================================

class GroqJudge(DeepEvalBaseLLM):

    def __init__(
        self,
        model: str,
        api_key: str,
    ):
        self.model = model

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )

        self.async_client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model

    def _parse_response(
        self,
        content: str,
        schema=None,
    ):
        if schema is None:
            return content

        if hasattr(schema, "model_validate_json"):
            return schema.model_validate_json(content)

        if hasattr(schema, "parse_raw"):
            return schema.parse_raw(content)

        return content

    def generate(
        self,
        prompt: str,
        schema: Optional[BaseModel] = None,
    ) -> Union[str, BaseModel]:

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError(
                "Groq judge returned an empty response."
            )

        return self._parse_response(content, schema)

    async def a_generate(
        self,
        prompt: str,
        schema: Optional[BaseModel] = None,
    ) -> Union[str, BaseModel]:

        response = await self.async_client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError(
                "Groq judge returned an empty response."
            )

        return self._parse_response(content, schema)


judge_model = GroqJudge(
    model=JUDGE_MODEL,
    api_key=GROQ_API_KEY,
)


# ============================================================
# GEVAL METRICS
# ============================================================

# ============================================================
# GEVAL METRICS - RUBRIC V3
# ============================================================

correctness_metric = GEval(
    name="Answer Correctness",

    criteria=(
        "Evaluate the factual correctness of the actual answer "
        "with respect to the user's specific question.\n\n"

        "Use the expected answer as a reference for the key facts "
        "and the retrieval context as evidence for whether "
        "agricultural claims are supported.\n\n"

        "Apply these rules:\n"
        "1. First identify exactly what the user is asking.\n"
        "2. Check whether the answer's relevant factual claims "
        "are accurate and consistent with the available evidence.\n"
        "3. Penalize incorrect facts, contradictions, misleading "
        "statements, and unsupported agricultural claims.\n"
        "4. Do not penalize different wording, language, or "
        "presentation when the meaning is correct.\n"
        "5. Do not penalize an answer for omitting unrelated "
        "information; evaluate omissions under completeness.\n"
        "6. Do not reward an answer merely because it is long.\n"
        "7. If the evidence is insufficient to verify a claim, "
        "consider that limitation instead of automatically "
        "assuming the claim is true or false.\n\n"

        "Assign a score from 0 to 1. A score of 1 means the "
        "answer is factually correct for the question and has "
        "no material factual errors. A score of 0 means the "
        "answer is fundamentally incorrect or misleading. "
        "Use intermediate scores according to the severity "
        "and importance of factual errors."
    ),

    evaluation_steps=[
        "Identify the precise information requested by the question.",
        "Compare the relevant claims in the actual answer with "
        "the expected answer and available retrieval context.",
        "Identify factual errors, contradictions, misleading claims, "
        "and claims that lack adequate contextual support.",
        "Ignore harmless wording differences and unrelated details.",
        "Assign a score from 0 to 1 based on factual correctness "
        "and the severity of any material errors."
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


completeness_metric = GEval(
    name="Answer Completeness",

    criteria=(
        "Evaluate how completely the actual answer addresses "
        "the user's specific question.\n\n"

        "The expected answer is a reference for the important "
        "information, but not every sentence or detail in it "
        "is necessarily required. Determine which facts are "
        "relevant to answering the actual question.\n\n"

        "Apply these rules:\n"
        "1. Identify the distinct information requirements "
        "implied by the question.\n"
        "2. Check whether the actual answer covers each important "
        "requirement accurately and sufficiently.\n"
        "3. Give credit for correct equivalent wording and "
        "reasonable paraphrases.\n"
        "4. Do not penalize missing details that are unrelated "
        "to the question or unnecessary to answer it.\n"
        "5. Penalize missing essential facts, incomplete "
        "instructions, or unanswered parts of a multi-part question.\n"
        "6. Do not give extra credit merely for repeating facts "
        "or adding irrelevant information.\n"
        "7. Use the retrieval context to understand which relevant "
        "facts are available, but do not require the answer to "
        "repeat every detail in the context.\n\n"

        "Assign a score from 0 to 1. A score of 1 means all "
        "important information required by the question is "
        "covered. A score of 0 means the answer provides "
        "virtually none of the information needed. Use "
        "intermediate scores according to the importance "
        "and amount of relevant information omitted."
    ),

    evaluation_steps=[
        "Identify the specific question and its distinct "
        "information requirements.",
        "Use the expected answer as a reference to identify "
        "important facts relevant to the question.",
        "Compare those requirements with the actual answer, "
        "giving credit for accurate paraphrases.",
        "Identify essential omissions while ignoring unrelated "
        "details from the expected answer or retrieval context.",
        "Assign a score from 0 to 1 according to how much "
        "important, question-relevant information is covered."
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
    """
    Convert retrieved context into a list of strings.
    Supports strings, lists, and LangChain Document objects.
    """

    if raw_context is None:
        return []

    if isinstance(raw_context, str):
        return [raw_context] if raw_context.strip() else []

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
    """
    Extract the answer from the graph output.
    Update the supported keys if your graph uses another key.
    """

    if not isinstance(result, dict):
        return ""

    for key in [
        "answer",
        "final_answer",
        "response",
        "output",
    ]:
        value = result.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def extract_context(result):
    """
    Extract RAG context from the graph output.
    """

    if not isinstance(result, dict):
        return []

    for key in [
        "rag_context",
        "retrieval_context",
        "context",
    ]:
        if result.get(key) is not None:
            return normalize_context(result[key])

    return []


def get_score(metric):
    """
    Return a numeric score or None.
    """

    score = getattr(metric, "score", None)

    if score is None:
        return None

    return float(score)


def get_reason(metric):
    """
    Return the metric's explanation.
    """

    reason = getattr(metric, "reason", "")

    if reason is None:
        return ""

    return str(reason)


def score_passed(score):
    if score is None:
        return False

    return score >= METRIC_THRESHOLD


def save_results(rows):
    """
    Append results to the CSV after each evaluated question.
    """

    if not rows:
        return

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_exists = (
        RESULTS_FILE.exists()
        and RESULTS_FILE.stat().st_size > 0
    )

    with RESULTS_FILE.open(
        mode="a",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
            extrasaction="ignore",
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(rows)


# ============================================================
# LOAD GOLDEN DATASET
# ============================================================

def load_golden_dataset():

    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {GOLDEN_PATH.resolve()}"
        )

    with GOLDEN_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        golden_data = json.load(file)

    # Support either a JSON list or a common wrapper object.
    if isinstance(golden_data, dict):

        for key in ["questions", "goldens", "data"]:
            if isinstance(golden_data.get(key), list):
                golden_data = golden_data[key]
                break

    if not isinstance(golden_data, list):
        raise ValueError(
            "Golden dataset must contain a list of records."
        )

    if not golden_data:
        raise ValueError(
            "Golden dataset is empty."
        )

    return golden_data


# ============================================================
# EVALUATE ONE QUESTION
# ============================================================

def evaluate_record(
    golden,
    record_index,
    run_id,
    args,
):
    """
    Run the graph for one golden question and evaluate its answer.
    """

    question = golden.get("query", "").strip()

    expected_answer = golden.get(
        "ideal_answer",
        "",
    )

    if not question:
        raise ValueError(
            "Golden record does not contain a valid 'query'."
        )

    if not expected_answer:
        raise ValueError(
            "Golden record does not contain 'ideal_answer'."
        )

    golden_id = golden.get(
        "id",
        f"index_{record_index}",
    )

    print("-" * 70)
    print("Record index:", record_index)
    print("Golden ID:", golden_id)
    print("Question:", question)

    # Run the existing LangGraph.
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
            "Graph returned an empty answer. "
            "Check the answer key in extract_answer()."
        )

    if not rag_context:
        raise ValueError(
            "Graph returned empty RAG context. "
            "Check the context key in extract_context()."
        )

    print("\nActual answer:")
    print(actual_answer)

    print("\nRetrieved context chunks:", len(rag_context))

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=expected_answer,
        retrieval_context=rag_context,
    )

    # Correctness evaluation.
    print("\nEvaluating correctness...")

    correctness_metric.measure(test_case)

    correctness_score = get_score(correctness_metric)
    correctness_reason = get_reason(correctness_metric)

    # Completeness evaluation.
    print("Evaluating completeness...")

    completeness_metric.measure(test_case)

    completeness_score = get_score(completeness_metric)
    completeness_reason = get_reason(completeness_metric)

    if correctness_score is None:
        raise ValueError(
            "Correctness metric did not return a score."
        )

    if completeness_score is None:
        raise ValueError(
            "Completeness metric did not return a score."
        )

    row = {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "run_id": run_id,
        "record_index": record_index,
        "golden_id": golden_id,
        "prompt_version": args.prompt_version,
        "correctness_rubric_version": (
            args.correctness_rubric_version
        ),
        "completeness_rubric_version": (
            args.completeness_rubric_version
        ),
        "judge_model": JUDGE_MODEL,
        "question": question,
        "expected_answer": expected_answer,
        "actual_answer": actual_answer,
        "rag_context": json.dumps(
            rag_context,
            ensure_ascii=False,
        ),
        "correctness_score": correctness_score,
        "correctness_passed": score_passed(
            correctness_score
        ),
        "correctness_reason": correctness_reason,
        "completeness_score": completeness_score,
        "completeness_passed": score_passed(
            completeness_score
        ),
        "completeness_reason": completeness_reason,
        "status": "SUCCESS",
        "error": "",
    }

    print("\nCorrectness score:", correctness_score)
    print("Correctness passed:", row["correctness_passed"])
    print("Completeness score:", completeness_score)
    print("Completeness passed:", row["completeness_passed"])

    return row


# ============================================================
# FAILED RECORD
# ============================================================

def create_failed_row(
    golden,
    record_index,
    run_id,
    args,
    error_message,
):

    return {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "run_id": run_id,
        "record_index": record_index,
        "golden_id": golden.get(
            "id",
            f"index_{record_index}",
        ),
        "prompt_version": args.prompt_version,
        "correctness_rubric_version": (
            args.correctness_rubric_version
        ),
        "completeness_rubric_version": (
            args.completeness_rubric_version
        ),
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
# ARGUMENT PARSER
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate AI Farmer Copilot using DeepEval G-Eval."
        )
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--index",
        type=int,
        default=None,
        help=(
            "Evaluate only one golden record using its "
            "zero-based index."
        ),
    )

    group.add_argument(
        "--all",
        action="store_true",
        help=(
            "Evaluate every record. This is also the default."
        ),
    )

    parser.add_argument(
        "--prompt-version",
        default=PROMPT_VERSION,
        help="Prompt version recorded in the CSV.",
    )

    parser.add_argument(
        "--correctness-rubric-version",
        default=CORRECTNESS_RUBRIC_VERSION,
        help="Correctness rubric version recorded in the CSV.",
    )

    parser.add_argument(
        "--completeness-rubric-version",
        default=COMPLETENESS_RUBRIC_VERSION,
        help="Completeness rubric version recorded in the CSV.",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    golden_data = load_golden_dataset()

    # Correct validation: None means evaluate the full dataset.
    if (
        args.index is not None
        and not 0 <= args.index < len(golden_data)
    ):
        raise IndexError(
            f"Invalid index {args.index}. "
            f"Dataset contains {len(golden_data)} records; "
            f"valid indexes are 0 to {len(golden_data) - 1}."
        )

    if args.index is not None:
        selected_records = [
            (args.index, golden_data[args.index])
        ]
    else:
        selected_records = list(
            enumerate(golden_data)
        )

    run_id = str(uuid.uuid4())

    successful_rows = []
    failed_records = []

    total = len(selected_records)

    print("\n" + "=" * 70)
    print("AI FARMER COPILOT - GOLDEN DATASET EVALUATION")
    print("=" * 70)
    print("Total records in dataset:", len(golden_data))
    print("Questions selected for evaluation:", total)
    print("Judge model:", JUDGE_MODEL)
    print("Run ID:", run_id)
    print("CSV output:", RESULTS_FILE.resolve())
    print("=" * 70)

    for position, (index, golden) in enumerate(
        selected_records,
        start=1,
    ):

        print(
            f"\n\nPROCESSING QUESTION {position}/{total}"
        )

        try:
            row = evaluate_record(
                golden=golden,
                record_index=index,
                run_id=run_id,
                args=args,
            )

            # Save immediately after each successful evaluation.
            save_results([row])

            successful_rows.append(row)

            print("\nSaved result to CSV.")

        except Exception as exc:

            error_message = (
                f"{type(exc).__name__}: {exc}"
            )

            failed_records.append(
                (index, error_message)
            )

            print("\nEVALUATION FAILED")
            print("Record index:", index)
            print("Error:", error_message)

            failed_row = create_failed_row(
                golden=golden,
                record_index=index,
                run_id=run_id,
                args=args,
                error_message=error_message,
            )

            try:
                # Save the failure too, then continue to next question.
                save_results([failed_row])
                print("Failure recorded in CSV.")

            except Exception as save_exc:
                print(
                    "Could not save failure row:",
                    repr(save_exc),
                )

            continue

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n\n" + "=" * 70)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 70)

    successful_count = len(successful_rows)
    failed_count = len(failed_records)

    print("Total questions selected:", total)
    print("Successfully evaluated:", successful_count)
    print("Failed evaluations:", failed_count)

    if successful_rows:

        correctness_scores = [
            float(row["correctness_score"])
            for row in successful_rows
        ]

        completeness_scores = [
            float(row["completeness_score"])
            for row in successful_rows
        ]

        average_correctness = (
            sum(correctness_scores)
            / len(correctness_scores)
        )

        average_completeness = (
            sum(completeness_scores)
            / len(completeness_scores)
        )

        correctness_pass_count = sum(
            row["correctness_passed"]
            for row in successful_rows
        )

        completeness_pass_count = sum(
            row["completeness_passed"]
            for row in successful_rows
        )

        correctness_pass_rate = (
            100 * correctness_pass_count
            / successful_count
        )

        completeness_pass_rate = (
            100 * completeness_pass_count
            / successful_count
        )

        print(
            "Average correctness:",
            round(average_correctness, 4),
        )

        print(
            "Average completeness:",
            round(average_completeness, 4),
        )

        print(
            "Correctness pass rate:",
            f"{correctness_pass_rate:.2f}%",
        )

        print(
            "Completeness pass rate:",
            f"{completeness_pass_rate:.2f}%",
        )

    if failed_records:

        print("\nFailed records:")

        for index, error_message in failed_records:
            print(f"Index {index}: {error_message}")

    print("\nCSV saved at:")
    print(RESULTS_FILE.resolve())

    print("=" * 70)

    # Return a non-zero exit code if any record failed.
    if failed_records:
        raise SystemExit(1)


if __name__ == "__main__":
    main()