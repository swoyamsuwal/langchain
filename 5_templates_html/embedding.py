from langchain_ollama import OllamaEmbeddings

def generate_embedding(content_text):
    """
    Generates an embedding vector for the given text using OllamaEmbeddings.
    """
    embedding_model = OllamaEmbeddings(model="llama3.2:1b")  # embedding model
    embedding_vector = embedding_model.embed_query(content_text)  # returns a list of floats
    return embedding_vector
