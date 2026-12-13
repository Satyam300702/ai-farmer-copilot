import json
import os
from ra import create_retriever
from deepeval import evaluate
from deepeval.models import LiteLLMModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric
from langchain_groq import ChatGroq

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

GOLDEN_PATH = "deep_eval/golden.json"
retriever = create_retriever()
with open(GOLDEN_PATH,"r",encoding="utf-8") as f:
    goldens = json.load(f)
    
judge_model = LiteLLMModel(
    model="groq/openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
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

faithfulness = FaithfulnessMetric(
    threshold=0.7,
    model = judge_model,
    include_reason=True,
    async_mode=False,
    evaluation_template=CustomFaithfulnessTemplate
    
)

goldens = goldens[:2]

test_cases = []

for golden in goldens:

    query = golden["query"]

    retrieved_docs = retriever.invoke(query)

    print("\n" + "=" * 80)
    print("QUERY:", query)
    print("=" * 80)

    for i, doc in enumerate(retrieved_docs, start=1):
        print(f"\n--- Retrieved Document {i} ---")
        print("CONTENT:")
        print(doc.page_content[:1500])

        print("\nMETADATA:")
        print(doc.metadata)

    retrieval_context = [
        doc.page_content
        for doc in retrieved_docs
    ]
    
    prompt = f"""
    Answer the question using ONLY the retrieved context.

    Rules:
    - Do not add information from your own knowledge.
    - Do not use outside knowledge.
    - Do not make assumptions.
    - Every factual statement must be supported by the context.
    - If the context does not contain enough information, say so.

    Retrieved Context:
    {retrieval_context}

    Question:
    {query}

    Answer:
    """

    response = llm.invoke(prompt)

    actual_answer = response.content
    
    
    test_case = LLMTestCase(
        input=query,
        actual_output=actual_answer,
        retrieval_context=retrieval_context
    )
    test_cases.append(test_case)

    
evaluate(
    test_cases,
    [faithfulness]
)