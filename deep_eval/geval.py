import json
import os
import csv
from pathlib import Path
from datetime import datetime
from openai import AsyncOpenAI
from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import LiteLLMModel
import argparse

from agent.graph import graph


GOLDEN_PATH = "deep_eval/golden_retrieval_crop_full_knowledge_base_v3.json"

with open(
    "deep_eval/golden_retrieval_crop_full_knowledge_base_v3.json",
    "r",
    encoding="utf-8",
) as f:
    golden_data = json.load(f)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--index",
    type=int,
    default=0,
    help="Golden dataset record index (0-based)",
)
args = parser.parse_args()

if not golden_data:
    raise ValueError("Golden dataset is empty.")

if not 0 <= args.index < len(golden_data):
    raise IndexError(
        f"Index must be between 0 and {len(golden_data) - 1}"
    )

golden = golden_data[args.index]
question = golden["query"].strip()
expected_answer = golden["ideal_answer"]

print("Selected golden ID:", golden.get("id"))
print("Selected question:", question)





# 3. Invoke your actual AI Farmer Copilot pipeline.
# IMPORTANT: Adapt the input dictionary to your FarmerState schema.
question = golden["query"].strip()


initial_state = {
    "user_input": question,
    "messages": [],
}

result = graph.invoke(
    initial_state,
    config={
        "configurable": {
            "thread_id": "geval-weed-debug-134"
        }
    },
)



# 4. Extract the actual answer from the graph output.
# Change "final_answer" to the real key returned by your graph.
actual_answer = result.get("answer", "")
rag_context = result.get("rag_context", "")

print("RAG error:", result.get("rag_error"))
print("Required tools:", result.get("required_tools"))
print("Actual answer:", actual_answer)

if not rag_context.strip():
    raise RuntimeError(
        "RAG context is empty. Fix retrieval/routing before G-Eval."
    )

if not isinstance(actual_answer, str) or not actual_answer.strip():
    raise ValueError("The graph did not return a non-empty answer.")

print("\nQUESTION:")
print(question)

print("\nACTUAL ANSWER FROM AI FARMER COPILOT:")
print(actual_answer)

# 5. Configure G-Eval to judge the two answers.
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY is not set in your environment.")

class GroqJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.model_name = "openai/gpt-oss-120b"
        self.client = AsyncOpenAI(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
        )

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model_name

    async def a_generate(self, prompt: str, schema=None) -> str:
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "user", "content": prompt}
            ],
        )

        output = response.choices[0].message.content or ""

        if schema is not None:
            return schema.model_validate_json(output)

        return output

    def generate(self, prompt: str, schema=None) -> str:
        import asyncio
        return asyncio.run(self.a_generate(prompt, schema))
correctness_metric = GEval(
    name="Answer Correctness",
    criteria=(
        "Judge whether the actual answer correctly answers the specific "
        "question. Focus on factual accuracy, relevance, and contradictions. "
        "Do not penalize the answer merely because it omits information "
        "that is not necessary to answer the question. Accept equivalent "
        "wording and Hindi or English responses. Penalize unsupported claims."
    ),
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    threshold=0.7,
    model=GroqJudge(),
)

# Metric 2: Completeness of the answer

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

completeness_metric = GEval(
    name="Answer Completeness",

    criteria="""
    Evaluate whether the actual answer covers all important facts
    required to answer the input question.

    Use the expected answer as a source of candidate facts, not as
    a requirement to reproduce every sentence.

    Use the retrieval context to check whether claims are supported.

    Do not penalize an answer for omitting unrelated information
    that is not necessary to answer the question.

    Do not reward unnecessary length or repetition.

    If a required fact is absent from the retrieval context, distinguish
    this retrieval limitation from an omission by the answer generator.

    Do not reward unsupported claims. Consider factual correctness
    separately from completeness.

    Score based on the proportion and importance of required facts
    actually covered by the answer.
    """,

    evaluation_steps=[
        "Identify the specific question being asked.",
        "Identify the important facts required to answer that question.",
        "Compare the actual answer with those required facts.",
        "Check whether the answer covers each important fact.",
        "Use the retrieval context to identify missing evidence.",
        "Ignore unrelated details that are not required by the question.",
        "Assign a score from 0 to 1 based on coverage of required facts.",
        "Explain which important facts are missing, if any."
    ],

    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,

    ],

    threshold=0.7,
    model=GroqJudge(),
)

   


test_case = LLMTestCase(
    input=question,
    actual_output=actual_answer,
    expected_output=expected_answer,
)


correctness_metric.measure(test_case)
completeness_metric.measure(test_case)


score = correctness_metric.score
passed = correctness_metric.is_successful()
reason = correctness_metric.reason


print("\n--- EVALUATION RESULTS ---")
print("Correctness:", correctness_metric.score)
print("Correctness passed:", correctness_metric.is_successful())
print("Correctness reason:", correctness_metric.reason)

print("\nCompleteness:", completeness_metric.score)
print("Completeness passed:", completeness_metric.is_successful())
print("Completeness reason:", completeness_metric.reason)



# Save G-Eval results to CSV

results_dir = Path("deep_eval/results")
results_dir.mkdir(parents=True, exist_ok=True)

# New file so the old CSV header remains unchanged
results_file = results_dir / "geval_results_v2.csv"

fieldnames = [
    "timestamp",
    "golden_id",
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
]

row = {
    "timestamp": datetime.now().astimezone().isoformat(
        timespec="seconds"
    ),
    "golden_id": golden.get("id", ""),
    "question": question,
    "expected_answer": expected_answer,
    "actual_answer": actual_answer,
    "rag_context": rag_context,
    "correctness_score": correctness_metric.score,
    "correctness_passed": correctness_metric.is_successful(),
    "correctness_reason": correctness_metric.reason or "",
    "completeness_score": completeness_metric.score,
    "completeness_passed": completeness_metric.is_successful(),
    "completeness_reason": completeness_metric.reason or "",
}

file_exists = results_file.exists() and results_file.stat().st_size > 0

with results_file.open("a", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)

    if not file_exists:
        writer.writeheader()

    writer.writerow(row)

print(f"\nResults saved to: {results_file.resolve()}")
