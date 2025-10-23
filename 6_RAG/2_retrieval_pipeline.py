from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

prespersistent_directory = "6_RAG/db/chroma_db"
embedding_model = OllamaEmbeddings(model="nomic-embed-text")

db = Chroma(
    persist_directory=prespersistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}  
)

query = "How much did Microsoft pay to acquire GitHub?"

retiever = db.as_retriever(search_kwargs={"k":5})

relevant_docs = retiever.invoke(query)

print(f"User Query: {query}")
print("--- Context ---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")