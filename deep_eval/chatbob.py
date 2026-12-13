import json
import os
from rag.retrive import retrieve_documents
from deepeval import evaluate
from deepeval.models import LiteLLMModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualPrecisionMetric,ContextualRecallMetric


GOLDEN_PATH = "deep_eval/golden_retrieval_crop_full_knowledge_base_v3.json"

LIMIT = 3

with open(GOLDEN_PATH,"r",encoding="utf-8") as f:
    goldens = json.load(f)
    
judge_model = LiteLLMModel(
    model="groq/openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

contextual_precision = ContextualPrecisionMetric(
    threshold=0.7,
    model=judge_model,
    include_reason=True
)

recall_metric = ContextualRecallMetric(
    threshold=0.7,
    model=judge_model,
    include_reason=True,
    async_mode=False,
)

goldens = goldens[:1]
results = []

for index, golden in enumerate(goldens,start=1):
    query = golden["query"]
    ideal_answer = golden["ideal_answer"]

    crop = golden.get("crop")
    category = golden.get("category")
    disease = golden.get("disease")

    print(f"\n{'=' * 60}")
    print(f"Test {index}: {golden.get('id', index)}")
    print(f"Query: {query}")
    print(f"Crop: {crop} | Category: {category}")

    try:
        # Call the actual project retriever.
        # Verify these argument names against your function.
        documents = retrieve_documents(
            question=query,
            crop=crop,
            category=category,
            topic=category,
            disease=disease,
        )

        # DeepEval expects a list of text chunks.
        retrieval_context = [
            doc.page_content
            for doc in (documents or [])
            if getattr(doc, "page_content", None)
        ]

        print(f"Retrieved chunks: {len(retrieval_context)}")

        if not retrieval_context:
            print("WARNING: No documents retrieved.")

        test_case = LLMTestCase(
            input=query,
            actual_output=(
                "Retrieval-only evaluation; "
                "answer generation is not being evaluated."
            ),
            expected_output=ideal_answer,
            retrieval_context=retrieval_context
        )
    except Exception as error:
        print(f"ERROR in test {golden.get('id')}: {error}")
        
    results.append(test_case)
    
evaluate(results,
         [contextual_precision,recall_metric])