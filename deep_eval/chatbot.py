
import json
import os
import time
import csv
from datetime import datetime

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from deepeval import evaluate
from deepeval.models import OllamaModel,LiteLLMModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)
from deepeval.metrics.faithfulness import FaithfulnessTemplate
from deepeval.metrics.answer_relevancy import AnswerRelevancyTemplate

from rag.retrive import retrieve_documents


load_dotenv()

# Files and evaluation settings
GOLDEN_PATH = "deep_eval/golden_retrieval_crop_full_knowledge_base_v3.json"
LIMIT = 1
DELAY_SECONDS = 15
'''
# LLM that generates answers
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
)
'''
# LLM that evaluates the generated answers
judge_model = LiteLLMModel(
    model="groq/openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

from deepeval.metrics.faithfulness import FaithfulnessTemplate


class CustomFaithfulnessTemplate(FaithfulnessTemplate):

    @staticmethod
    def generate_claims(actual_output: str):
        return f"""
Extract all factual claims from the following answer.

IMPORTANT:
- Extract only factual claims.
- Return ONLY valid JSON.
- Do not include markdown.
- Do not include any text outside the JSON.

Required JSON format:
{{
    "claims": [
        "claim 1",
        "claim 2"
    ]
}}

Answer:
{actual_output}

JSON:
"""

    @staticmethod
    def generate_verdicts(
        claims: str,
        retrieval_context: str
    ):
        return f"""
Determine whether each claim is supported by the retrieved context.

IMPORTANT:
- Every verdict MUST contain all three fields:
  "claim"
  "verdict"
  "reason"
- "verdict" MUST be exactly "yes" or "no".
- NEVER omit the "reason" field.
- The reason MUST explain why the claim is or is not supported.
- Use ONLY the retrieved context as evidence.
- Do not use outside knowledge.
- Return ONLY valid JSON.
- Do not include markdown.
- Do not include any text outside the JSON.

Required JSON format:
{{
    "verdicts": [
        {{
            "claim": "example claim",
            "verdict": "yes",
            "reason": "The retrieved context explicitly supports this claim."
        }}
    ]
}}

Claims:
{claims}

Retrieved Context:
{retrieval_context}

JSON:
"""


class CustomAnswerRelevancyTemplate(AnswerRelevancyTemplate):

    @staticmethod
    def generate_statements(**kwargs):
        input_text = kwargs.get("input", "")
        actual_output = kwargs.get("actual_output", "")

        return f"""
Given the user question and the actual answer, identify the statements
in the answer that should be evaluated for relevance to the question.

IMPORTANT:
- Extract the meaningful statements from the actual answer.
- Do not add information.
- Return ONLY valid JSON.
- Do not include markdown.
- Do not include text outside the JSON.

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
        actual_output = kwargs.get("actual_output", "")
        statements = kwargs.get("statements", "")

        return f"""
Determine whether each statement from the actual answer is relevant
to the user's question.

IMPORTANT:
- Every verdict MUST contain:
  "statement"
  "verdict"
  "reason"
- "verdict" MUST be exactly "yes" or "no".
- NEVER omit "reason".
- The reason must explain why the statement is relevant or irrelevant.
- Judge ONLY answer relevance.
- Do NOT judge factual correctness.
- Do NOT use outside knowledge.
- Return ONLY valid JSON.
- Do not include markdown.
- Do not include any text outside the JSON.

Required JSON format:
{{
    "verdicts": [
        {{
            "statement": "example statement",
            "verdict": "yes",
            "reason": "This statement directly addresses the user's question."
        }}
    ]
}}

User Question:
{input_text}

Actual Answer:
{actual_output}

Statements:
{statements}

JSON:
"""

    @staticmethod
    def generate_reason(**kwargs):
        score = kwargs.get("score", "")
        verdicts = kwargs.get("verdicts", "")

        return f"""
Explain the Answer Relevancy score.

Score:
{score}

Verdicts:
{verdicts}

Return a concise explanation of why the answer received this score.
"""




# Evaluation metrics
faithfulness = FaithfulnessMetric(
    threshold=0.7,
    model=judge_model,
    include_reason=True,
    async_mode=False,
    evaluation_template=CustomFaithfulnessTemplate,
)

answer_relevancy = AnswerRelevancyMetric(
    threshold = 0.7,
    model = judge_model,
    include_reason=True,
    async_mode=False,
    evaluation_template=CustomAnswerRelevancyTemplate
)


# Load questions
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY missing. Check your .env file.")

with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
    goldens = json.load(file)

goldens = goldens[:LIMIT]

test_cases = []

for index, golden in enumerate(goldens):

    query = golden["query"]

    print("\n" + "=" * 70)
    print("QUESTION:", query)

    # Retrieve relevant documents
    docs = retrieve_documents(
    question=query,
    crop=golden.get("crop"),
    category=golden.get("category"),
    topic=None,
    disease=None,
)

    if not docs:
        print("No documents retrieved. Skipping this question.")
        continue

    # Print retrieved documents and their metadata
    for number, doc in enumerate(docs, start=1):
        print(f"\n--- Retrieved document {number} ---")
        print(doc.page_content[:1000])
        print("Metadata:", doc.metadata)

    retrieval_context = [
        doc.page_content for doc in docs
    ]

    # Generate an answer using only retrieved context
    prompt = f"""
Answer the question using ONLY the retrieved context.

Rules:
- Do not use outside knowledge.
- Do not make assumptions.
- Every factual statement must be supported by the context.
- If the context is insufficient, say so.
- Answer in the same language as the question.

Retrieved context:
{chr(10).join(retrieval_context)}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)
    actual_answer = response.content

    print("\nGENERATED ANSWER:")
    print(actual_answer)

    # Create DeepEval test case
    test_cases.append(
        LLMTestCase(
            input=query,
            actual_output=actual_answer,
            retrieval_context=retrieval_context,
        )
    )

    if index < len(goldens) - 1:
        time.sleep(DELAY_SECONDS)

    

# Run evaluation and save results
if test_cases:
    evaluation_result = evaluate(
        test_cases,
        [faithfulness, answer_relevancy]
    )

    # Create results folder
    results_dir = "evaluation_results"
    os.makedirs(results_dir, exist_ok=True)

    timestamp = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    jsonl_path = os.path.join(
        results_dir, "evaluation_history.jsonl"
    )
    csv_path = os.path.join(
        results_dir, "evaluation_history.csv"
    )

    json_records = []
    csv_rows = []

    for test_case, test_result in zip(
        test_cases, evaluation_result.test_results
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
            "metrics": metrics,
        }

        json_records.append(record)

        csv_rows.append({
            "timestamp": timestamp,
            "question": test_case.input,
            "answer": test_case.actual_output,
            "faithfulness_score": (
                metrics.get("Faithfulness") or {}
            ).get("score"),
            "faithfulness_passed": (
                metrics.get("Faithfulness") or {}
            ).get("passed"),
            "faithfulness_reason": (
                metrics.get("Faithfulness") or {}
            ).get("reason"),
            "answer_relevancy_score": (
                metrics.get("Answer Relevancy") or {}
            ).get("score"),
            "answer_relevancy_passed": (
                metrics.get("Answer Relevancy") or {}
            ).get("passed"),
            "answer_relevancy_reason": (
                metrics.get("Answer Relevancy") or {}
            ).get("reason"),
        })

    # Append each run to JSONL
    with open(jsonl_path, "a", encoding="utf-8") as file:
        for record in json_records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # Append each run to CSV
    csv_fields = [
        "timestamp",
        "question",
        "answer",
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
        csv_path, "a", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=csv_fields
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(csv_rows)

    print("\nEvaluation results saved successfully!")
    print("JSONL:", os.path.abspath(jsonl_path))
    print("CSV:", os.path.abspath(csv_path))

else:
    print("No test cases available for evaluation.")
