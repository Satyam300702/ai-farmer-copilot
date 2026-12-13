from langchain_groq import ChatGroq
from dotenv import load_dotenv


from .config import LLM_MODEL, LLM_TEMPERATURE
load_dotenv()

def get_llm():

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE
    )

    return llm
