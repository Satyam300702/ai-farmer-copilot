
import json
from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np
from huggingface_hub import hf_hub_download


VISION_DIR = Path(__file__).resolve().parent

MODEL_REPO_ID = "singhjii1330/ai-farmer-copilot-resnet50"
MODEL_FILENAME = "plant_disease_resnet50.keras"

CLASS_NAMES_PATH = VISION_DIR / "class_names.json"


# Load class names without loading TensorFlow
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)


@lru_cache(maxsize=1)
def load_model():
    """Download and load the model only when prediction is requested."""

    import tensorflow as tf

    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME,
        repo_type="model"
    )

    model = tf.keras.models.load_model(model_path)

    print("Model loaded successfully from Hugging Face")

    return model


def predict_disease(image_path):

    image_path = str(image_path)

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    image = np.asarray(image, dtype=np.float32)
    image = np.expand_dims(image, axis=0)

    model = load_model()

    prediction = model.predict(image, verbose=0)

    predicted_index = int(np.argmax(prediction[0]))

    classifier_class = class_names[predicted_index]
    confidence = prediction[0][predicted_index]

    return classifier_class, float(confidence)
