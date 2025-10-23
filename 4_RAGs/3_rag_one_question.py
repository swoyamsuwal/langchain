import os

# Import Chroma for working with the vector database
from langchain_chroma import Chroma
# Import Ollama LLM and embeddings for connecting with models
from langchain_ollama import OllamaLLM,OllamaEmbeddings
# Import message classes (used to send messages to human or LLM)
from langchain_core.messages import HumanMessage,SystemMessage

# Get the current file directory (where this script is located)
current_dir = os.path.dirname(__file__)

# Build the path to the persistent Chroma database folder
# Add extra path to connect only set in string 
presistent_directory = os.path.join(current_dir,"db","chroma_db_metadata")

# Set the embeddings model from Ollama
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Load the vector database with embeddings
db = Chroma(persist_directory=presistent_directory,embedding_function=embeddings)

# Define the query
query = "What is Data Quality and Integration Challenges"

# Create a retriever to fetch the top 3 most similar chunk
retriver = db.as_retriever(search_type="similarity",search_kwargs={"k":3},)

# Run the retriever on the query (actually fetch relevant docs)
relevent_docs = retriver.invoke(query)

print("\n--- Relevant Documents ---")

# Loop through all the retrieved documents and print content + source
# Related data form filtered of db
for i,doc in enumerate(relevent_docs,1):
    print(f"Document{i}:\n{doc.page_content}\n")
    print(f"Source: {doc.metadata['source']}\n")

# Final query
combined_input = (
    "Here are some documents that might help answer the question: "
    + query
    + "\n\n Relevant Documents: \n"
    # Join all the retrieved document contents with double line breaks (\n\n)
    + "\n\n".join([doc.page_content for doc in relevent_docs])
    + "\n\nPlease provide a rough answer based only on the provided documents. If the answer is not found in the documents, respond with 'I'm not sure'."
)

# Loading model
llm = OllamaLLM(model="llama3.2:1b")

# Seting a Persona for LLM 
messages = [
    SystemMessage(content="You are a helpful assistance"),
    HumanMessage(content=combined_input)
]

result = llm.invoke(messages)
print("\n --- Generated Response --- \n")
print(result)