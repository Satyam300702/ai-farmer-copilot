import json

from rag.config import CROP_KNOWLEDGE_PATH



with open(CROP_KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
    crop_data = json.load(f)



disease_lookup = {}

for crop_item in crop_data:

    crop = crop_item["crop"]

    for disease in crop_item.get("diseases", []):

        classifier_class = disease.get("class")

        if classifier_class:

            disease_lookup[classifier_class] = {
                "crop": crop,
                "disease": disease.get("disease")
            }


def get_disease_document(classifier_class):

    return disease_lookup.get(classifier_class)