import json
import os
from ra import create_retriever
from deepeval import evaluate
from deepeval.models import LiteLLMModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric

GOLDEN_PATH = "deep_eval/golden.json"
retriever = create_retriever()
with open(GOLDEN_PATH,"r",encoding="utf-8") as f:
    goldens = json.load(f)
    
judge_model = LiteLLMModel(
    model="groq/openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

contextual_recall = ContextualRecallMetric(
    threshold=0.7,
    model=judge_model,
    include_reason=True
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
    
    test_case = LLMTestCase(
        input=query,
        expected_output=golden["ideal_answer"],
        actual_output="Retrieval-only evaluation",
        retrieval_context=retrieval_context
    )
    
evaluate(test_cases,
         [contextual_recall])
