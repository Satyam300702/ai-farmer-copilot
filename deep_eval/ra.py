
from langchain_chroma import Chroma
from rag.embedding import get_embeddings


def create_retriever():
    embeddings = get_embeddings()

    vectorstore3 = Chroma(
        persist_directory=".fastapi",
        embedding_function=embeddings
    )

    retriever = vectorstore3.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 2}
    )

    return retriever
