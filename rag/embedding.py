"""from langchain_huggingface import HuggingFaceEmbeddings
from .config import EMBEDDING_MODEL


def get_embeddings():

    embedding = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    return embedding"""
    

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from .config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embeddings():
    """Initialize the embedding model once per process."""
    print("Loading embedding model...")

    embedding = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    print("Embedding model loaded successfully.")
    return embedding
