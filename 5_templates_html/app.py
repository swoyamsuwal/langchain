from flask import Flask, request, jsonify
from flask_cors import CORS
from mail_Template import generate_template_mail as generate_mail_template
from embedding import generate_embedding  
from top_5_recommendation import generate_embedding, fetch_all_embeddings, cosine_similarity

app = Flask(__name__)
CORS(app)  # allow cross-origin requests

@app.route('/generate-template-mail', methods=['POST'])
def generate_template_mail_route():
    data = request.json
    user_prompt = data.get("user_prompt")
    if not user_prompt:
        return jsonify({"error": "No prompt provided"}), 400
    try:
        result = generate_mail_template(user_prompt)
        return jsonify({"htmlCss": str(result)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------- Route to generate embeddings ----------------
@app.route('/embedding-content', methods=['POST'])
def embedding_content_route():
    data = request.json
    content_text = data.get("content")
    if not content_text:
        return jsonify({"error": "No content provided"}), 400
    try:
        embedding_vector = generate_embedding(content_text)
        # Return embedding so it can be sent to another route or saved
        return jsonify({"embedding": embedding_vector})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
@app.route('/top-5-recommendation', methods=['POST'])
def top_5_recommendation_route():
    """
    Returns top 5 similar products based on content embedding
    """
    data = request.json
    content_text = data.get("content")
    if not content_text:
        return jsonify({"error": "No content provided"}), 400

    try:
        # Generate embedding for the input content
        input_embedding = generate_embedding(content_text)

        # Fetch all existing embeddings from DB
        rows = fetch_all_embeddings()

        # Compute similarity
        similarities = []
        for row in rows:
            doc_id, doc_content, doc_embedding = row
            sim_score = cosine_similarity(input_embedding, doc_embedding)
            similarities.append((sim_score, doc_id, doc_content))

        # Sort by similarity descending and take top 5
        top_5 = sorted(similarities, key=lambda x: x[0], reverse=True)[:5]

        recommendations = [{"id": doc_id, "content": doc_content, "score": float(score)} 
                           for score, doc_id, doc_content in top_5]

        return jsonify({"recommendations": recommendations})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
