import psycopg2
import numpy as np
from langchain_ollama import OllamaEmbeddings

# ---------------- Database Configuration ----------------
DB_NAME = "product"
DB_USER = "postgres"
DB_PASSWORD = "12345678"
DB_HOST = "localhost"
DB_PORT = "5432"

# ---------------- Embedding Model ----------------
embedding_model = OllamaEmbeddings(model="llama3.2:1b")

# ---------------- Helper Functions ----------------
def generate_embedding(content_text):
    """Generate embedding vector for given content"""
    return embedding_model.embed_query(content_text)

import json

def fetch_all_embeddings():
    """
    Fetch all rows with embeddings from the documents table.
    Returns a list of tuples: (id, content, embedding)
    """
    conn = psycopg2.connect(
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD,
        host=DB_HOST, port=DB_PORT
    )
    cur = conn.cursor()
    cur.execute("SELECT id, content, embedding FROM documents WHERE embedding IS NOT NULL;")
    rows = cur.fetchall()
    cur.close()
    conn.close()

    # Convert embedding from string to list of floats if needed
    fixed_rows = []
    for doc_id, content, embedding in rows:
        if isinstance(embedding, str):
            try:
                embedding_list = json.loads(embedding)  # parse JSON string
            except:
                # fallback if embedding is space-separated
                embedding_list = [float(x) for x in embedding.strip('[]').split()]
        else:
            embedding_list = embedding  # already numeric
        fixed_rows.append((doc_id, content, embedding_list))
    return fixed_rows


def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two vectors"""
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
        return 0
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# ---------------- Top 5 Recommendation Function ----------------
def top_5_recommendation_content(content_text):
    """
    Returns top 5 document IDs most similar to the given content.
    """
    try:
        # Generate embedding for input content
        input_embedding = generate_embedding(content_text)

        # Fetch all existing embeddings from DB
        rows = fetch_all_embeddings()  # [(id, embedding), ...]

        # Compute similarity
        similarities = []
        for doc_id, doc_embedding in rows:
            sim_score = cosine_similarity(input_embedding, doc_embedding)
            similarities.append((sim_score, doc_id))

        # Sort by similarity descending and take top 5
        top_5 = sorted(similarities, key=lambda x: x[0], reverse=True)[:5]

        # Return only the IDs
        top_5_ids = [doc_id for score, doc_id in top_5]
        return top_5_ids

    except Exception as e:
        print(f"Error in top_5_recommendation_content: {e}")
        return []
