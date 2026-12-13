from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric
import os
from deepeval.models import LiteLLMModel


judge_model = LiteLLMModel( model="groq/openai/gpt-oss-120b",
                           api_key=os.getenv("GROQ_API_KEY"),
                           temperature=0 )

test_case = LLMTestCase(
    input = "What is Python",
    
    actual_output=(
        "Python is a high-level programming language "
        "created by Guido van Rossum"
    ),
    
    retrieval_context=[
        "Python is a high-level, general-purpose programming language",
        "Python was created by Guido van Rossum"
    ]
    
)

Faithfulness_metric = FaithfulnessMetric(
    threshold=0.8,model = judge_model
)

from deepeval import evaluate

evaluate(
    test_cases=[test_case],
    metrics=[Faithfulness_metric]
)