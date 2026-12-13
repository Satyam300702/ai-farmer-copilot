import json
from langchain_core.documents import Document
from .config import CROP_KNOWLEDGE_PATH


def get_documents():

    with open(CROP_KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []

    for item in data:

        documents.append(
            Document(
                page_content=item["knowledge"]["explanation"],

                metadata={
                    "id": item["id"],
                    "crop": item["crop"],
                    "category": item["category"],
                    "topic": item["topic"],
                    "source": item["source"]["reference"]
                }
            )
        )

    return documents