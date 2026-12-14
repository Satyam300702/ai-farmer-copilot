
from .vectorstore import get_vector_store
from .config import RETRIEVER_K


def retrieve_documents(
    question: str,
    crop: str = None,
    category: str = None,
    topic: str = None,
    disease: str = None
):
    vectorstore = get_vector_store()

    search_kwargs = {
        "k": RETRIEVER_K
    }

    filters = {}

    # Crop filter
    if crop:
        crop_aliases = {
            "maize": ["Corn (Maize)", "Maize", "Corn"],
            "corn": ["Corn (Maize)", "Maize", "Corn"],
            "apple": ["Apple", "apple", "sev", "Sev"],
            "blueberry":["BlueBerry","blueberry","Blueberry","blueberries"],
            "blueberries": ["Blueberry", "blueberry", "Blueberries", "blueberries"],
            "cherry":["Cherry","cherry"],
            "grape":["Grape","grape","Grapes","grapes"],
            "grapes":["Grape","grape","Grapes","grapes"],
            "orange":["Orange","orange","santra","Santra","Narangi","narangi"],
            "peach":["Peach","peach"],
            "potato":["Potato","potato","aalu","Aalu"],
            "raspberry":["Raspberry","raspberry","RaspBerry"],
            "soybean":["Soybean","soybean"],
            "squash":["Squash","squash"],
            "strawberry":["Strawberry","strawberry"],
            "tomato":["Tomato","tomato","Tamatar","tamatar"],
    
        }

        crop_key = crop.strip().lower()
        crop_values = crop_aliases.get(
            crop_key,
            [crop.strip()]
        )

        if len(crop_values) == 1:
            filters["crop"] = crop_values[0]
        else:
            filters["crop"] = {"$in": crop_values}

    # Category filter
    if category and category.strip().lower() != "none":
        filters["category"] = category.strip()
        

    # Disease filter
    if disease:
        filters["disease"] = disease.strip().lower()

    # Combine metadata filters
    if len(filters) == 1:
        search_kwargs["filter"] = filters

    elif len(filters) > 1:
        search_kwargs["filter"] = {
            "$and": [
                {key: value}
                for key, value in filters.items()
            ]
        }

    print("DEBUG metadata filters:", filters)
    print("DEBUG search kwargs:", search_kwargs)

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs=search_kwargs
    )

    documents = retriever.invoke(question)

    print("DEBUG retrieved documents:", len(documents))

    return documents
