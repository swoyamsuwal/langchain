# ---------------- Step 0: Importing necessary libraries ----------------
import os  # For handling file paths and checking directories

# LangChain utilities
from langchain.text_splitter import CharacterTextSplitter  # To split large text into smaller chunks
from langchain_community.document_loaders import TextLoader  # To load text files as documents
from langchain_chroma import Chroma  # Chroma is our vector store for embeddings
from langchain_ollama import OllamaEmbeddings, OllamaLLM  # For embeddings and LLM (LLaMA) interaction

# ---------------- Step 1: Define file paths ----------------
# Get the current directory path of this script.
current_dir = os.path.dirname(os.path.abspath(__file__))
print(current_dir)

# Path to the document we want to load
file_path = os.path.join(current_dir, "documents", "AI.txt") 
print("Path is only set as a string not in local DIR \n", file_path)

# Path to store Chroma's vector store (this is persistent storage)
persistent_directory = os.path.join(current_dir, "db", "chroma_db")
print("Path is only set as a string not in local DIR \n",  persistent_directory)

# ---------------- Step 2: Check if vector store exists ---------------- 
# Vector stores store embeddings of our documents for fast retrieval
if not os.path.exists(persistent_directory):
    # If the folder does not exist, it means we have to create the vector store from scratch
    print("Persistent directory does not exist. Initializing vector store...")

    # First, ensure our document exists
    if not os.path.exists(file_path):
        # If the file is missing, stop execution and tell the user
        raise FileNotFoundError(f"The file {file_path} does not exist. Please check the path")

    # ---------------- Step 2a: Load the document ----------------
    # TextLoader reads the content of the file and converts it into a LangChain Document object
    # We specify encoding="utf-8" to avoid Unicode errors
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()  # Load all content from AI.txt into a list of Document objects
    print(documents)

    # ---------------- Step 2b: Split text into chunks ----------------
    # Large documents should be split into smaller chunks so embeddings capture context better
    # chunk_size = max characters per chunk
    # chunk_overlap = how many characters overlap between consecutive chunks
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)  # Split document into multiple chunks

    # Print some debug info to check how many chunks we have
    print(f"\nNumber of document chunks: {len(docs)}")
    # print(f"Sample chunk:\n{docs[0].page_content}\n")  # Show first 500 chars

    # ---------------- Step 2c: Create embeddings ----------------
    # OllamaEmbeddings converts text chunks into vector embeddings
    # Each chunk is now represented as a vector in high-dimensional space
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    print("Conversing data ", docs)
    # ---------------- Step 2d: Create and persist vector store ----------------
    # Chroma stores embeddings and allows us to quickly search for relevant chunks
    # Persistent_directory → your path
    # Persist_directory → tells Chroma “store the DB here”
    # from_documents tells data to insert in databse.
    db = Chroma.from_documents(docs, embeddings, persist_directory=persistent_directory)
    # Now the vector store is saved on disk for future use

# ---------------- Step 3: Load existing vector store ----------------
else:
    # If the persistent vector store already exists, just load it
    print("Vector store already exists. Loading it...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory=persistent_directory, embedding_function=embeddings)

# ---------------- Step 4: Set up retrieval ----------------
# Convert the vector store into a retriever object
# search_type="similarity" tells it to fetch the most similar chunks
# k=5 means we want the top 5 relevant chunks per query
retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 5})
print(retriever)

# ---------------- Step 5: Initialize LLaMA LLM ----------------
# OllamaLLM is used to generate answers from the retrieved context
llm = OllamaLLM(model="llama3.2:1b")  # LLaMA 3 1B model

# ---------------- Step 6: Query ----------------
query = "What are the main ideas in AI.txt?"

# Retrieve top relevant document chunks using the retriever
# invoke() is the modern method for retrieval in LangChain
docs = retriever.invoke(query)

# ---------------- Step 7: Debug retrieved chunks ----------------
print("\n--- Retrieved Chunks ---")

# If docs is empty (no chunks found)
if not docs:
    print("⚠️ No relevant documents found in retrieval")
else:
    # Use a normal loop with range
    
    for i in range(len(docs)):
        print(" --- Hello --- ")
        d = docs[i]  # get the i-th document
        # Print chunk number and first 200 characters
        print("Chunk", i, ":", d.page_content[:200], "...\n")

# ---------------- Step 8: Prepare context for LLM ----------------
# Combine all retrieved chunks into a single string to feed into LLaMA
context = "\n\n".join(d.page_content for d in docs)
print("Retrieved Chunks  \n", context)
prompt = f"Answer the question based on the context below.\n\nContext:\n{context}\n\nQuestion: {query}"

# ---------------- Step 9: Generate answer ----------------
response = llm.invoke(prompt)  # Ask LLaMA to answer based on the retrieved context

# ---------------- Step 10: Print the answer ----------------
print("\n--- LLaMA Answer ---")
print(response)
