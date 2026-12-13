
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from huggingface_hub import hf_hub_download


VISION_DIR = Path(__file__).resolve().parent

MODEL_REPO_ID = "singhjii1330/ai-farmer-copilot-resnet50"
MODEL_FILENAME = "plant_disease_resnet50.keras"

CLASS_NAMES_PATH = VISION_DIR / "class_names.json"


# Download model from Hugging Face (uses local cache if available)
MODEL_PATH = hf_hub_download(
    repo_id=MODEL_REPO_ID,
    filename=MODEL_FILENAME,
    repo_type="model"
)

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully from Hugging Face")


# Load class names
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)


def predict_disease(image_path):

    image_path = str(image_path)

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    image = np.asarray(image, dtype=np.float32)
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)

    predicted_index = int(np.argmax(prediction[0]))

    classifier_class = class_names[predicted_index]
    confidence = prediction[0][predicted_index]

    return classifier_class, float(confidence)
