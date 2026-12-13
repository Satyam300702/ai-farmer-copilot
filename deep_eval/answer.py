import json
import os
from ra import create_retriever
from deepeval import evaluate
from deepeval.models import LiteLLMModel
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from langchain_groq import ChatGroq
from deepeval.metrics.answer_relevancy import AnswerRelevancyTemplate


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

answer_relevency = AnswerRelevancyMetric(
    threshold = 0.7,
    model = judge_model,
    include_reason = True,
    async_mode=False,
    evaluation_template=CustomAnswerRelevancyTemplate
    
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
        input = query,
        actual_output = actual_answer,
        retrieval_context=retrieval_context
    )
    test_cases.append(test_case)
    
evaluate(
    test_cases,
    [answer_relevency]
)