
import os
import json
import time
import csv
from datetime import datetime

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.models import LiteLLMModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)
from deepeval.metrics.faithfulness import FaithfulnessTemplate
from deepeval.metrics.answer_relevancy import AnswerRelevancyTemplate

from langchain_core.messages import HumanMessage

# IMPORTANT:
# Change this import to the module that exports your compiled LangGraph.
# Example only: from agent.graph import graph
from agent.graph import graph


load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

GOLDEN_PATH = (
    "deep_eval/golden_retrieval_crop_full_knowledge_base_v3.json"
)

LIMIT = 3
DELAY_SECONDS = 15
RESULTS_DIR = "evaluation_results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# JUDGE MODEL
# This model evaluates the graph's answer.
# It does NOT generate the answer for the user.
# ============================================================

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY missing. Check your .env file."
    )

judge_model = LiteLLMModel(
    model="groq/openai/gpt-oss-120b",
    api_key=api_key,
    temperature=0,
)



# ============================================================
# CUSTOM FAITHFULNESS TEMPLATE
# ============================================================

class CustomFaithfulnessTemplate(FaithfulnessTemplate):

    @staticmethod
    def generate_claims(actual_output: str):
        return f"""
Extract the factual claims from the answer.

Return ONLY valid JSON in this format:
{{
    "claims": [
        "claim 1",
        "claim 2"
    ]
}}

Do not include markdown or text outside the JSON.

Answer:
{actual_output}
"""

    @staticmethod
    def generate_verdicts(
        claims: str,
        retrieval_context: str
    ):
        return f"""
Determine whether each claim is supported by the retrieved context.

Rules:
- Use only the retrieved context as evidence.
- The verdict must be exactly "yes" or "no".
- Each verdict object must contain ONLY "verdict" and "reason".
- Do NOT include a "claim" field.
- Return valid JSON only, without markdown.

Required JSON format:
{{
    "verdicts": [
        {{
            "verdict": "yes",
            "reason": "The retrieved context supports this claim."
        }},
        {{
            "verdict": "no",
            "reason": "The retrieved context does not support this claim."
        }}
    ]
}}

Claims:
{claims}

Retrieved Context:
{retrieval_context}

JSON:
"""


# ============================================================
# CUSTOM ANSWER RELEVANCY TEMPLATE
# ============================================================

class CustomAnswerRelevancyTemplate(AnswerRelevancyTemplate):

    @staticmethod
    def generate_statements(**kwargs):
        input_text = kwargs.get("input", "")
        actual_output = kwargs.get("actual_output", "")

        return f"""
Extract meaningful statements from the actual answer that can
be evaluated for relevance to the user's question.

Rules:
- Extract statements from the answer only.
- Do not add new information.
- Return valid JSON only, without markdown.

Required JSON format:
{{
    "statements": [
        "statement 1",
        "statement 2"
    ]
}}

User Question:
{input_text}

Actual Answer:
{actual_output}

JSON:
"""

    @staticmethod
    def generate_verdicts(**kwargs):
        input_text = kwargs.get("input", "")
        statements = kwargs.get("statements", "")

        return f"""
Determine whether each statement is relevant to the user's question.

Rules:
- Judge relevance, not factual correctness.
- Use the question to determine relevance.
- The verdict must be exactly "yes" or "no".
- Each verdict object must contain ONLY "verdict" and "reason".
- Do NOT include a "statement" field.
- Return valid JSON only, without markdown.

Required JSON format:
{{
    "verdicts": [
        {{
            "verdict": "yes",
            "reason": "The statement directly addresses the question."
        }},
        {{
            "verdict": "no",
            "reason": "The statement is unrelated to the question."
        }}
    ]
}}

User Question:
{input_text}

Statements:
{statements}

JSON:
"""

    @staticmethod
    def generate_reason(**kwargs):
        score = kwargs.get("score", "")
        verdicts = kwargs.get("verdicts", "")

        return f"""
Explain the Answer Relevancy score concisely.

Score:
{score}

Verdicts:
{verdicts}
"""



# ============================================================
# EVALUATION METRICS
# ============================================================

faithfulness = FaithfulnessMetric(
    threshold=0.7,
    model=judge_model,
    include_reason=True,
    async_mode=False,
    evaluation_template=CustomFaithfulnessTemplate,
)

answer_relevancy = AnswerRelevancyMetric(
    threshold=0.7,
    model=judge_model,
    include_reason=True,
    async_mode=False,
    evaluation_template=CustomAnswerRelevancyTemplate,
)


# ============================================================
# HELPER: EXTRACT CONTEXT FROM GRAPH OUTPUT
# ============================================================

def normalize_context(context):
    """
    DeepEval expects retrieval_context as a list of strings.
    Supports a string, a list of strings, or document objects.
    """

    if context is None:
        return []

    if isinstance(context, str):
        return [context] if context.strip() else []

    if isinstance(context, list):
        normalized = []

        for item in context:
            if isinstance(item, str):
                if item.strip():
                    normalized.append(item)

            elif hasattr(item, "page_content"):
                content = item.page_content
                if content and content.strip():
                    normalized.append(content)

            elif item is not None:
                value = str(item)
                if value.strip():
                    normalized.append(value)

        return normalized

    if hasattr(context, "page_content"):
        content = context.page_content
        return [content] if content and content.strip() else []

    value = str(context)
    return [value] if value.strip() else []


# ============================================================
# HELPER: GET GRAPH ANSWER
# ============================================================

def run_farmer_graph(query, index):
    """
    Invokes the actual LangGraph application.
    The graph itself generates the answer.
    """

    initial_state = {
        "user_input": query,
        "messages": [HumanMessage(content=query)],
    }

    # A unique thread prevents one test's conversation history
    # from leaking into another test.
    config = {
        "configurable": {
            "thread_id": f"deep_eval_{index}_{time.time_ns()}"
        }
    }

    start_time = time.perf_counter()

    result = graph.invoke(
        initial_state,
        config=config,
    )

    latency = time.perf_counter() - start_time

    if not isinstance(result, dict):
        raise TypeError(
            "Expected graph.invoke() to return a dictionary. "
            f"Received: {type(result).__name__}"
        )

    actual_answer = result.get("answer")

    if not actual_answer:
        raise ValueError(
            "The graph returned no 'answer'. "
            "Check the final answer node and its output state."
        )

    # Use the context actually used by the graph.
    # This must correspond to the answer being evaluated.
    retrieval_context = normalize_context(
        result.get("rag_context")
    )

    return actual_answer, retrieval_context, latency


# ============================================================
# LOAD GOLDEN QUESTIONS
# ============================================================

with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
    goldens = json.load(file)

if not isinstance(goldens, list):
    raise ValueError(
        "The golden dataset must be a JSON list of questions."
    )

goldens = goldens[:LIMIT]

test_cases = []
run_records = []


# ============================================================
# RUN GRAPH AND PREPARE DEEPEVAL TEST CASES
# ============================================================

for index, golden in enumerate(goldens, start=1):

    query = golden["query"]

    print("\n" + "=" * 70)
    print(f"TEST {index}/{len(goldens)}")
    print("QUESTION:", query)

    try:
        # The actual application graph generates the answer.
        actual_answer, retrieval_context, graph_latency = (
            run_farmer_graph(query, index)
        )

        print(f"\nGraph latency: {graph_latency:.2f} seconds")

        print("\nGRAPH-GENERATED ANSWER:")
        print(actual_answer)

        print("\nGRAPH RETRIEVAL CONTEXT:")
        if retrieval_context:
            for number, context in enumerate(
                retrieval_context, start=1
            ):
                print(f"\n--- Context {number} ---")
                print(context[:1500])
        else:
            print("No RAG context returned by the graph.")

        # Faithfulness cannot be meaningfully assessed against
        # retrieved evidence if no context is available.
        if not retrieval_context:
            print(
                "\nSkipping this test: the graph returned no "
                "RAG context for faithfulness evaluation."
            )
            continue

        test_case = LLMTestCase(
            input=query,
            actual_output=actual_answer,
            retrieval_context=retrieval_context,
        )

        test_cases.append(test_case)

        run_records.append({
            "question": query,
            "answer": actual_answer,
            "retrieval_context": retrieval_context,
            "graph_latency_seconds": round(graph_latency, 3),
        })

    except Exception as exc:
        print(f"\nERROR while processing question: {exc}")
        continue

    if index < len(goldens):
        time.sleep(DELAY_SECONDS)


# ============================================================
# RUN DEEPEVAL
# ============================================================

if not test_cases:
    print(
        "\nNo test cases available. Check graph output, "
        "RAG context, and graph import."
    )
    raise SystemExit(1)

print("\n" + "=" * 70)
print("Running DeepEval metrics...")
print(f"Test cases: {len(test_cases)}")

evaluation_result = evaluate(
    test_cases,
    [faithfulness,answer_relevancy],
)


# ============================================================
# SAVE RESULTS TO JSONL AND CSV
# ============================================================

timestamp = datetime.now().astimezone().isoformat(
    timespec="seconds"
)

jsonl_path = os.path.join(
    RESULTS_DIR,
    "evaluation_history.jsonl",
)

csv_path = os.path.join(
    RESULTS_DIR,
    "evaluation_history.csv",
)

json_records = []
csv_rows = []

for test_case, test_result, run_record in zip(
    test_cases,
    evaluation_result.test_results,
    run_records,
):
    metrics = {}

    for metric in test_result.metrics_data:
        metrics[metric.name] = {
            "score": metric.score,
            "threshold": metric.threshold,
            "passed": metric.success,
            "reason": metric.reason,
        }

    record = {
        "timestamp": timestamp,
        "question": test_case.input,
        "answer": test_case.actual_output,
        "retrieval_context": test_case.retrieval_context,
        "graph_latency_seconds": run_record[
            "graph_latency_seconds"
        ],
        "metrics": metrics,
    }

    json_records.append(record)

    faithfulness_data = metrics.get("Faithfulness", {})
    relevancy_data = metrics.get("Answer Relevancy", {})

    csv_rows.append({
        "timestamp": timestamp,
        "question": test_case.input,
        "answer": test_case.actual_output,
        "graph_latency_seconds": run_record[
            "graph_latency_seconds"
        ],
        "faithfulness_score": faithfulness_data.get("score"),
        "faithfulness_passed": faithfulness_data.get("passed"),
        "faithfulness_reason": faithfulness_data.get("reason"),
        "answer_relevancy_score": relevancy_data.get("score"),
        "answer_relevancy_passed": relevancy_data.get("passed"),
        "answer_relevancy_reason": relevancy_data.get("reason"),
    })


# Append JSONL history
with open(jsonl_path, "a", encoding="utf-8") as file:
    for record in json_records:
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


# Append CSV history
csv_fields = [
    "timestamp",
    "question",
    "answer",
    "graph_latency_seconds",
    "faithfulness_score",
    "faithfulness_passed",
    "faithfulness_reason",
    "answer_relevancy_score",
    "answer_relevancy_passed",
    "answer_relevancy_reason",
]

file_exists = (
    os.path.exists(csv_path)
    and os.path.getsize(csv_path) > 0
)

with open(
    csv_path,
    "a",
    newline="",
    encoding="utf-8-sig",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=csv_fields,
    )

    if not file_exists:
        writer.writeheader()

    writer.writerows(csv_rows)


print("\n" + "=" * 70)
print("EVALUATION FINISHED")
print("JSONL:", os.path.abspath(jsonl_path))
print("CSV:  ", os.path.abspath(csv_path))
