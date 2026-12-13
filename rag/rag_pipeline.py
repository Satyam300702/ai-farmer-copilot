from pathlib import Path
from dotenv import load_dotenv

from .retrive import get_retriever
from .prompt import create_prompt
from .llm import get_llm

load_dotenv()

llm = get_llm()


def build_context(docs):

    context_parts = []

    for doc in docs:

        context_parts.append(
            f"""
CROP:
{doc.metadata.get("crop", "Unknown")}

CATEGORY:
{doc.metadata.get("category", "Unknown")}

CONTENT:
{doc.page_content}
"""
        )

    return "\n\n".join(context_parts)


def ask_farmer(question):

    # Retrieve relevant documents
    retriever = get_retriever()

    docs = retriever.invoke(question)

    # Internal debugging only
    print("\n===== RETRIEVED DOCUMENTS =====")

    for i, doc in enumerate(docs):

        print(f"\n--- Document {i + 1} ---")
        print("Crop:", doc.metadata.get("crop"))
        print("Category:", doc.metadata.get("category"))
        print("Content:", doc.page_content)

    # No relevant information
    if not docs:

        return {
            "answer": (
                "Mujhe diye gaye agricultural knowledge base "
                "me iski sufficient information nahi mili."
            ),
            "sources": []
        }

    # Build context
    context = build_context(docs)

    # Create prompt
    prompt = create_prompt(
        context,
        question
    )

    # Generate final answer
    response = llm.invoke(prompt)

    answer = response.content

    # Sources internally
    sources = []

    for doc in docs:

        sources.append({
            "source": Path(
                doc.metadata.get("source", "Unknown")
            ).name,
            "category": doc.metadata.get(
                "category",
                "Unknown"
            )
        })

    return {
        "answer": answer,
        "sources": sources
    }