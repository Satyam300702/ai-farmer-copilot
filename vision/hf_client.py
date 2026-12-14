
import json
import os
from pathlib import Path

import requests


SPACE_URL = os.getenv(
    "HF_VISION_API_URL",
    "https://singhjii1330-ai-farmer-copilot-vision.hf.space"
).rstrip("/")

HF_TOKEN = os.getenv("HF_TOKEN")

HF_HEADERS = (
    {"Authorization": f"Bearer {HF_TOKEN}"}
    if HF_TOKEN else {}
)


def predict_disease_remote(image_path: str):

    image_file = Path(image_path)

    if not image_file.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Step 1: Upload image
    upload_url = f"{SPACE_URL}/gradio_api/upload"

    with image_file.open("rb") as image:
        response = requests.post(
            upload_url,
            headers=HF_HEADERS,
            files={
                "files": (
                    image_file.name,
                    image,
                    "image/jpeg"
                )
            },
            timeout=120
        )

    response.raise_for_status()

    uploaded_files = response.json()

    if not uploaded_files:
        raise RuntimeError(
            "Hugging Face image upload failed"
        )

    uploaded_path = uploaded_files[0]

    # Step 2: Start prediction
    predict_url = (
        f"{SPACE_URL}/gradio_api/call/v2/predict_disease"
    )

    payload = {
        "image": {
            "path": uploaded_path,
            "meta": {
                "_type": "gradio.FileData"
            }
        }
    }

    response = requests.post(
        predict_url,
        headers=HF_HEADERS,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    event_id = response.json().get("event_id")

    if not event_id:
        raise RuntimeError(
            "No event_id returned by Hugging Face Space"
        )

    # Step 3: Get prediction result through SSE
    result_url = (
        f"{SPACE_URL}/gradio_api/call/predict_disease/{event_id}"
    )

    with requests.get(
        result_url,
        headers=HF_HEADERS,
        stream=True,
        timeout=(30, 180)
    ) as response:

        response.raise_for_status()

        result_data = None
        current_event = None

        for line in response.iter_lines(decode_unicode=True):

            if not line:
                continue

            if line.startswith("event:"):
                current_event = line[6:].strip()

            elif line.startswith("data:"):
                raw_data = line[5:].strip()

                if raw_data:
                    result_data = json.loads(raw_data)

                if current_event == "complete":
                    break

    if not result_data:
        raise RuntimeError(
            "No prediction result received from Hugging Face"
        )

    output = (
        result_data[0]
        if isinstance(result_data, list)
        else result_data
    )

    if not isinstance(output, str):
        raise RuntimeError(
            f"Unexpected prediction response: {output}"
        )

    if "Prediction Error:" in output:
        raise RuntimeError(output)

    disease_line = next(
        (
            line for line in output.splitlines()
            if line.startswith("Predicted Disease:")
        ),
        None
    )

    confidence_line = next(
        (
            line for line in output.splitlines()
            if line.startswith("Confidence:")
        ),
        None
    )

    if not disease_line or not confidence_line:
        raise RuntimeError(
            f"Could not parse prediction response: {output}"
        )

    classifier_class = disease_line.split(":", 1)[1].strip()

    confidence_percent = float(
        confidence_line.split(":", 1)[1]
        .strip()
        .replace("%", "")
    )

    confidence = confidence_percent / 100.0

    return classifier_class, float(confidence)
