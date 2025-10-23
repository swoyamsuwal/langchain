# update_embeddings.py

import psycopg2
from langchain_ollama import OllamaEmbeddings

# ---------------- Database Configuration ----------------
DB_NAME = "product"
DB_USER = "postgres"
DB_PASSWORD = "12345678"
DB_HOST = "localhost"
DB_PORT = "5432"

# ---------------- Embedding Function ----------------
def generate_embedding(content_text):
    """
    Generates an embedding vector for the given text using OllamaEmbeddings.
    """
    embedding_model = OllamaEmbeddings(model="llama3.2:1b")
    embedding_vector = embedding_model.embed_query(content_text)
    return embedding_vector

# ---------------- Database Functions ----------------
def get_rows_without_embedding():
    """Fetch all rows where embedding is NULL"""
    conn = psycopg2.connect(
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD,
        host=DB_HOST, port=DB_PORT
    )
    cur = conn.cursor()
    cur.execute("SELECT id, content FROM documents WHERE embedding IS NULL ORDER BY id ASC;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

def update_embedding(doc_id, embedding_vector):
    """Update embedding for a specific row by ID"""
    conn = psycopg2.connect(
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD,
        host=DB_HOST, port=DB_PORT
    )
    cur = conn.cursor()
    cur.execute(
        "UPDATE documents SET embedding=%s WHERE id=%s;",
        (embedding_vector, doc_id)
    )
    conn.commit()
    cur.close()
    conn.close()

# ---------------- Main Batch Processing ----------------
def embed_all_rows():
    rows = get_rows_without_embedding()
    if not rows:
        print("No rows without embeddings found!")
        return

    print(f"Found {len(rows)} rows to embed.")
    
    for doc_id, content in rows:
        try:
            print(f"Embedding ID {doc_id}...")
            embedding_vector = generate_embedding(content)
            update_embedding(doc_id, embedding_vector)
            print(f"Updated embedding for ID {doc_id}.")
        except Exception as e:
            print(f"Error processing ID {doc_id}: {e}")

    print("All rows have been processed!")

# ---------------- Run ----------------
if __name__ == "__main__":
    embed_all_rows()
