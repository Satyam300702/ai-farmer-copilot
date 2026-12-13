"""from pathlib import Path
from langchain_chroma import Chroma
from .config import CHROMA_PATH
from .embedding import get_embeddings
from .document_loader import get_documents


def get_vector_store():
    embedding = get_embeddings()
    
    if Path(CHROMA_PATH).exists():
        print("ChromaDB already exits")
        print("Loading existing ChromaDB")
        
        vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embedding
            
        )
        
    else:
        
        print("ChromaDB not found")
        print("Creating new ChromaDB")
        documents = get_documents()
        

       

        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embedding,
            persist_directory=CHROMA_PATH
        )

        print("New ChromaDB created successfully.")

    return vectorstore """
    


from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from .config import CHROMA_PATH
from .embedding import get_embeddings
from .document_loader import get_documents


@lru_cache(maxsize=1)
def get_vector_store():
    """Load or create the vector store once per process."""

    embedding = get_embeddings()

    if Path(CHROMA_PATH).exists():
        print("ChromaDB already exists")
        print("Loading existing ChromaDB")

        vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embedding
        )

    else:
        print("ChromaDB not found")
        print("Creating new ChromaDB")

        documents = get_documents()

        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embedding,
            persist_directory=CHROMA_PATH
        )

        print("New ChromaDB created successfully.")

    return vectorstore



        
        