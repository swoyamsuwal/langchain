import os
from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # path of current script
DOCS_FOLDER = os.path.join(BASE_DIR, "docs")  # docs inside rags folder
PERSISTENT_DIRECTORY = os.path.join(BASE_DIR, "db", "chroma_db")

def load_documents(docs_path=DOCS_FOLDER):
    """Load all text files from the docs directory"""
    print("Looking for docs folder at:", os.path.abspath(docs_path))
    print(f"Loading documents from {docs_path}...")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create it and add your company files.")
    
    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=lambda path: TextLoader(path, encoding="utf-8")
    )
    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}. Please add your company documents.")
    
    for i,doc in enumerate(documents[:2]):
        print(f"/Documents{i+1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")
    return documents

def split_documents(documents,chunk_size=1000,chunk_overlap=0):
    """Split documents into smaller chunks with overlap"""
    print("Splitting documents into chunks...")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)
    for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("-" * 50)
        
    if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")
    
    return chunks

def create_vector_store(chunks, persist_directory="6_RAG/db/chroma_db"):
    """Create and persist ChromaDB vector store"""
    print("Creating embeddings and storing in ChromaDB...")

    embedding_model = OllamaEmbeddings(model="nomic-embed-text")
    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
         documents=chunks,
         embedding=embedding_model,
         persist_directory=persist_directory, 
         collection_metadata={"hnsw:space": "cosine"}
    )
    print("--- Finished creating vector store ---")
    
    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore


def main():
    """Main ingestion pipeline"""
    print("=== RAG Document Ingestion Pipeline ===\n")

    docs_path = DOCS_FOLDER 
    persistent_directory = "6_RAG/db/chroma_db"

    if os.path.exists(persistent_directory):
        print("Path present")

        embedding_model = OllamaEmbeddings(model="nomic-embed-text")
        vectorstore = Chroma(
            persist_directory=persistent_directory,
            embedding_function=embedding_model,
            collection_metadata={"hnsw:space": "cosine"}
        )
        print(f"Loded existing vector store with {vectorstore._collection.count()} documents")
        return vectorstore
    
    print("Persistent directory does not exist. Initializing vector store...\n")

    documents = load_documents(docs_path)

    chunks = split_documents(documents)

    vectorstore = create_vector_store(chunks,persistent_directory)
    print("\n Ingestion complete! Your documents are now ready for RAG queries.")
    return vectorstore


if  __name__=="__main__":
    main()