from flask import Flask, render_template, request
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os

# ==========================================
# Flask App
# ==========================================
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# 1. Environment / Groq Client
# ==========================================
load_dotenv()

# Read from environment (Cloud Run) or .env (local)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# ==========================================
# 2. Load FAISS Index + Metadata
# ==========================================
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "tn_faiss.index")
META_JSON_PATH = os.path.join(BASE_DIR, "tn_meta.json")

print("Loading FAISS index from:", FAISS_INDEX_PATH)
faiss_index = faiss.read_index(FAISS_INDEX_PATH)

print("Loading metadata from:", META_JSON_PATH)
with open(META_JSON_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)

docs = meta["docs"]
sources = meta["sources"]

# ==========================================
# 3. Embedding Model
# ==========================================
EMB_MODEL_NAME = "intfloat/multilingual-e5-small"
embed_model = SentenceTransformer(EMB_MODEL_NAME)

def embed_text(text_list):
    vectors = embed_model.encode(
        text_list,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return vectors.astype("float32")

# ==========================================
# 4. Retrieval Function
# ==========================================
def retrieve(query, k=5):
    """
    Finds top-k similar chunks using FAISS.
    Returns list of dicts: {text, source}.
    """
    q_emb = embed_text([query])
    distances, idxs = faiss_index.search(q_emb, k)

    results = []
    for i in idxs[0]:
        results.append({
            "text": docs[i],
            "source": sources[i]
        })
    return results

# ==========================================
# 5. Prompt Builder + Groq Answer
# ==========================================
def is_small_talk(text: str) -> bool:
    text = text.lower().strip()
    greetings = [
        "hi", "hello", "hey", "vanakkam",
        "good morning", "good evening", "good afternoon"
    ]
    return text in greetings or len(text.split()) <= 2

def generate_rag_answer(query: str, ctx_chunks):
    if not client:
        return (
            "⚠ GROQ_API_KEY is not configured on the server. "
            "Please set it as an environment variable."
        )

    context_text = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in ctx_chunks
    )

    prompt = f"""
You are *TN Vazikatti AI*, a Tamil Nadu e-Governance Assistant.

Use ONLY the information inside the <context> block.
If the information is not available there, clearly say so.

<context>
{context_text}
</context>

<user_question>
{query}
</user_question>

Your task:
1. First answer in clear ENGLISH.
2. Then give the SAME answer in clear TAMIL.
3. If the context does NOT contain the answer:
   English: "Information not available."
   Tamil: "தகவல் கிடைக்கவில்லை."
4. Keep the tone formal and government-style.

<final_answer>
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful Tamil Nadu Government Information Assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=600,
    )

    return response.choices[0].message.content.strip()

def generate_small_talk_answer(query: str):
    if not client:
        return (
            "⚠ GROQ_API_KEY is not configured on the server. "
            "Please set it as an environment variable."
        )

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": "You are a friendly Tamil Nadu Government Assistant."
            },
            {
                "role": "user",
                "content": f"Respond politely in English and Tamil to: {query}"
            }
        ],
        temperature=0.5,
        max_tokens=300,
    )

    return response.choices[0].message.content.strip()

# ==========================================
# 6. Routes
# ==========================================
@app.route("/")
def index():
    return render_template("index.html", active_page="home")

@app.route("/chat", methods=["GET", "POST"])
def chat():
    answer = None
    ctx_chunks = []
    error = None
    user_query = ""

    if request.method == "POST":
        user_query = request.form.get("query", "").strip()

        if not user_query:
            error = "Please enter a question."
        else:
            try:
                if is_small_talk(user_query):
                    answer = generate_small_talk_answer(user_query)
                    ctx_chunks = []
                else:
                    ctx_chunks = retrieve(user_query, k=5)
                    answer = generate_rag_answer(user_query, ctx_chunks)
            except Exception as e:
                error = f"Something went wrong: {e}"

    return render_template(
        "chat.html",
        active_page="chat",
        answer=answer,
        ctx_chunks=ctx_chunks,
        error=error,
        user_query=user_query
    )

# ==========================================
# Main
# ==========================================
if __name__ == "__main__":
    # Cloud Run likes 8080, local also fine
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)
