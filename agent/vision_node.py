from agent.state import FarmerState
from vision.predict import predict_disease
from vision.disease_query import get_disease_document


def vision_node(state: FarmerState):
    print(">>> VISION NODE EXECUTED <<<")
    print(">>> STATE IMAGE PATH:", repr(state.get("image_path")))



    image_path = state.get("image_path")



    if not image_path:
        return {
            "classifier_class": None,
            "disease": None,
            "confidence": None,
            "crop": None,
            "vision_error":"No image was provided"
        }
        
    try:
        print("Image:", image_path)

        classifier_class, confidence = predict_disease(
            image_path
        )
        print("Predicted class:", repr(classifier_class))
        print("Confidence:", confidence)

        disease_doc = get_disease_document(
            classifier_class
        )
        
        print("Disease document:", disease_doc)
        
        if disease_doc is None:

            return {
                "classifier_class": classifier_class,
                "disease": None,
                "confidence": confidence,
                "crop": None,
                "vision_error":(
                   f"No disease information found for "
                   f"classifier class: {classifier_class}"
                )
            }

        crop = disease_doc["crop"]
        disease = disease_doc["disease"]

        return {
            "crop": crop,
            "classifier_class": classifier_class,
            "disease": disease,
            "confidence": confidence,
            "vision_error":None
        }
    except Exception as e:
        print("Vision error:",e)
        
        return {
            "classifier_class":None,
            "disease":None,
            "confidence":None,
            "crop":None,
            "vision_error":str(e)
        }