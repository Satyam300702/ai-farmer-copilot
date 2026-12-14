
from langchain_core.documents import Document
from .config import CROP_KNOWLEDGE_PATH
import json


def get_documents():

    with open(CROP_KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []

    # General crop knowledge
    general_fields = [
        "land_prep",
        "sowing",
        "irrigation",
        "fertilizer",
        "nutrient_deficiency",
        "pest",
        "weed",
        "spray",
        "harvesting",
    ]

    for item in data:

        crop = item.get("crop", "Unknown")

        for field in general_fields:

            content = item.get(field)

            if content:
                documents.append(
                    Document(
                        page_content=f"""
CROP: {crop}
CATEGORY: {field}

KNOWLEDGE:
{content}
""".strip(),
                        metadata={
                            "crop": crop,
                            "category": field,
                            "topic": field,
                            "source": CROP_KNOWLEDGE_PATH,
                        },
                    )
                )

        # Individual disease knowledge
        for disease in item.get("diseases", []):

            disease_name = disease.get("disease", "Unknown")

            disease_content = "\n".join(
                f"{key.upper()}: {value}"
                for key, value in disease.items()
                if key not in ["class", "in_trained_model", "model_note"]
            )

            documents.append(
                Document(
                    page_content=f"""
CROP: {crop}
CATEGORY: disease
DISEASE: {disease_name}

{disease_content}
""".strip(),
                    metadata={
                        "crop": crop,
                        "category": "disease",
                        "topic": "symptoms and management",
                        "disease": disease_name.strip().lower(),
                        "source": CROP_KNOWLEDGE_PATH,
                    },
                )
            )

    print(f"Total knowledge documents created: {len(documents)}")

    return documents
