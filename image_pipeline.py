
from vision.predict import predict_disease
from a import get_disease_document
from disease_prompt import create_disease_prompt, create_disease_question_prompt

from rag.llm import get_llm




llm = get_llm()


def ask_from_image(image_path,question=None):

    # 1. Image se disease predict
    predicted_class, confidence = predict_disease(
        image_path
    )


    # 2. Disease JSON se exact lookup
    disease_document = get_disease_document(
        predicted_class
    )

    # 3. JSON me disease nahi mili
    if disease_document is None:

        return {
            "disease": predicted_class,
            "classifier_class": predicted_class,
            "confidence": confidence,
            "answer": (
                "Mujhe detected disease ke liye "
                "agricultural knowledge base me "
                "sufficient information nahi mili."
            ),
            "sources": []
        }

    # 4. Disease JSON ka data context me convert
    context = f"""
Crop:
{disease_document["crop"]}

Disease:
{disease_document["disease"]}

Type:
{disease_document["type"]}

Cause:
{disease_document["cause"]}

Symptoms:
{disease_document["symptoms"]}

Favorable Conditions:
{disease_document["favorable_conditions"]}

Treatment:
{disease_document["treatment"]}
"""

    if question:

        prompt = create_disease_question_prompt(
            context=context,
            classifier_class=predicted_class,
            question=question
        )

    else:

        prompt = create_disease_prompt(
            context=context,
            classifier_class=predicted_class
        )


    # ============================================================
    # STEP 6: Ask LLM
    # ============================================================

    response = llm.invoke(
        prompt
    )


    # ============================================================
    # STEP 7: Return result
    # ============================================================

    return {
        "disease": disease_document["disease"],

        "classifier_class": predicted_class,

        "confidence": confidence,

        "answer": response.content,

        "sources": [
            {
                "source": "disease_classes_detailed.json"
            }
        ]
    }