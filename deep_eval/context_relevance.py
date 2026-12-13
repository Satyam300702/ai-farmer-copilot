import json
import os
from rag.retrive import retrieve_documents
from deepeval import evaluate
from deepeval.models import LiteLLMModel
from deepeval.metrics import ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase
from langchain_groq import ChatGroq

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

GOLDEN_PATH = "deep_eval/golden_retrieval_crop_full_knowledge_base_v3.json"
LIMIT = 1
DELAY_SECONDS = 15
with open(GOLDEN_PATH,"r",encoding="utf-8") as f:
    goldens = json.load(f)
    
judge_model = LiteLLMModel(
    model="groq/openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

from deepeval.metrics.contextual_relevancy import ContextualRelevancyTemplate
from deepeval.metrics import ContextualRelevancyMetric


class CustomContextualRelevancyTemplate(ContextualRelevancyTemplate):

    @staticmethod
    def generate_verdicts(input: str, context: str):
        return f"""
Based on the input and context, determine whether each statement
in the context is relevant to the input.

IMPORTANT:
- Every verdict MUST contain all three fields:
  "statement"
  "verdict"
  "reason"
- "verdict" MUST be exactly "yes" or "no".
- NEVER omit "reason".
- Return ONLY valid JSON.
- Do not include markdown.
- Do not include any text outside the JSON.

Required JSON format:

{{
    "verdicts": [
        {{
            "statement": "...",
            "verdict": "yes",
            "reason": "..."
        }}
    ]
}}

Input:
{input}

Context:
{context}

JSON:
"""

contextual_relevancy = ContextualRelevancyMetric(
    threshold=0.7,
    model=judge_model,
    include_reason=True,
    async_mode=False,
    evaluation_template=CustomContextualRelevancyTemplate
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

if test_cases:
    evaluate(
        test_cases,
        [contextual_relevancy]
    )
else:
    print("No test cases available for evaluation.")