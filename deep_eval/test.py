from ra import create_retriever
retriever = create_retriever()

docs = retriever.invoke("What is FastAPI?")

for doc in docs:
    print(doc.page_content)
    print(doc.metadata)
    print("-" * 50)