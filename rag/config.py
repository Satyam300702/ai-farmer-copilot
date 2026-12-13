CROP_KNOWLEDGE_PATH = "crop_full_knowledge_base_v3.json"
CHROMA_PATH = "vector_database"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
URL = "https://api.open-meteo.com/v1/forecast"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

RETRIEVER_K = 4

LLM_MODEL = "openai/gpt-oss-20b"
LLM_TEMPERATURE = 0

import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
