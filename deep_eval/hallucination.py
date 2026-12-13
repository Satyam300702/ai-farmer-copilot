import json
import os
import time
import uuid
from rag.retrive import retrieve_documents
from deepeval import evaluate
from deepeval.models import LiteLLMModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from agent.graph import graph
from langchain_core.messages import HumanMessage
load_dotenv()
GOLDEN_PATH = "deep_eval/golden_retrieval_crop_full_knowledge_base_v3.json"
LIMIT = 1

with open(GOLDEN_PATH,"r",encoding="utf-8") as f:
    goldens = json.load(f)

judge_model = LiteLLMModel(
    model="groq/openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)



hallucination_metric = HallucinationMetric(
    threshold=0.7,
    model=judge_model,
    include_reason=True,
    async_mode=False,
)


for index, golden in enumerate(goldens):
    question = golden["query"]

    print("\n" + "=" * 70)
    print("QUESTION:", question)

    # Retrieve reference context for evaluating the answer.
    # This is separate from the retrieval performed inside the agent.
    docs = retrieve_documents(
        question=question,
        crop=golden.get("crop"),
        category=golden.get("category"),
        topic=None,
        disease=None,
    )

    if not docs:
        print("No reference documents found. Skipping.")
        continue

    trusted_context = [doc.page_content for doc in docs]

    # Invoke the actual AI Farmer Copilot LangGraph agent.
    thread_id = f"hallucination-{uuid.uuid4()}"

    result = graph.invoke(
        {
            "user_input": question,
            "image_path": None,
            "messages": [HumanMessage(content=question)],
        },
        config={
            "configurable": {
                "thread_id": thread_id
            }
        },
    )

    # Extract the agent's final answer.
    actual_answer = result.get("answer")

    if not actual_answer:
        print("Agent returned no answer. Available keys:", result.keys())
        continue

    print("\nAI FARMER COPILOT ANSWER:")
    print(actual_answer)

    # Prefer the context actually retrieved by the agent, if exposed.
    agent_context = result.get("rag_context")

    if isinstance(agent_context, str):
        agent_context = [agent_context] if agent_context.strip() else []

    elif isinstance(agent_context, list):
        agent_context = [
            item.page_content if hasattr(item, "page_content") else str(item)
            for item in agent_context
        ]

    else:
        agent_context = []

    # HallucinationMetric requires `context`.
    # Use agent context when available; otherwise use reference documents.
    evaluation_context = agent_context or trusted_context

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        context=evaluation_context,
        retrieval_context=evaluation_context,
    )

    hallucination_metric.measure(test_case)

    print("\n--- HALLUCINATION EVALUATION ---")
    print("Score:", hallucination_metric.score)
    print("Passed:", hallucination_metric.is_successful())
    print("Reason:", hallucination_metric.reason)
