
from pathlib import Path
from agent.state import FarmerState
from rag.retrive import retrieve_documents


def build_rag_context(documents):

    context_parts = []

    for doc in documents:

        context_parts.append(
            f"""
CROP: {doc.metadata.get("crop", "Unknown")}
CATEGORY: {doc.metadata.get("category", "Unknown")}
DISEASE: {doc.metadata.get("disease", "Unknown")}

KNOWLEDGE:
{doc.page_content}
""".strip()
        )

    return "\n\n".join(context_parts)


def rag_node(state: FarmerState):

    try:

        question = state.get("user_input", "")

        crop = state.get("crop")
        category = state.get("category")
        topic = state.get("topic")
        disease = state.get("disease")

        # Use the original farmer question for semantic retrieval.
        # Do not prepend crop, topic, or disease to the query.
        rag_query = question

        print("\n========== RAG DEBUG ==========")
        print("Current question:", question)
        print("Crop filter:", repr(crop))
        print("Category filter:", repr(category))
        print("Topic:", repr(topic))
        print("Disease filter:", repr(disease))
        print("Final RAG query:", rag_query)

        documents = retrieve_documents(
            question=rag_query,
            crop=crop,
            category=category,
            topic=topic,
            disease=disease
        )

        print("Retrieved documents count:", len(documents))

        for i, doc in enumerate(documents, start=1):
            print(f"\n--- Document {i} ---")
            print("Metadata:", doc.metadata)
            print("Content:", doc.page_content[:700])

        if not documents:

            return {
                "rag_context": "",
                "rag_sources": [],
                "rag_error": "No relevant documents were found."
            }

        rag_context = build_rag_context(documents)

        sources = []

        for doc in documents:

            sources.append({
                "source": Path(
                    doc.metadata.get("source", "unknown")
                ).name,
                "crop": doc.metadata.get("crop"),
                "disease": doc.metadata.get("disease")
            })

        return {
            "rag_context": rag_context,
            "rag_sources": sources,
            "rag_error": None
        }

    except Exception as e:

        print("RAG error:", e)

        return {
            "rag_context": "",
            "rag_sources": [],
            "rag_error": str(e)
        }
