from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

def create_retriever():
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore3 = Chroma(
        persist_directory=".fastapi",
        embedding_function=embeddings
    )
    retriever = vectorstore3.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 2
        }
    )

    return retriever
