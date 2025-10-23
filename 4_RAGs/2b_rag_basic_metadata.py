import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

current_dir = os.path.dirname(os.path.abspath(__file__))
db_dir = os.path.join(current_dir, "db")
presistent_directory = os.path.join(db_dir,"chroma_db_metadata")

embeddings = OllamaEmbeddings(model="nomic-embed-text")

db = Chroma(persist_directory=presistent_directory,embedding_function=embeddings)

query = "What is Data Quality and Integration Challenges"

retriver = db.as_retriever(search_type="similarity_score_threshold",search_kwargs={"k":3,"score_threshold":0.2},)

relevant_docs = retriver.invoke(query)

print("\n--- Relevant Documents ---")

for i,doc in enumerate(relevant_docs,1):
    print(f"Documents {i}:\n{doc.page_content}\n")
    print(f"Source: {doc.metadata['source']}\n")