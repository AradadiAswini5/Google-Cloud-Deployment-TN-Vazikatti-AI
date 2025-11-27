import os
import json
import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

OUTPUT_META = os.path.join(BASE_DIR, "tn_meta.json")
OUTPUT_INDEX = os.path.join(BASE_DIR, "tn_faiss.index")

# ----------------------------
# Load embedding model
# ----------------------------
print("Loading embedding model: intfloat/multilingual-e5-small ...")
embed_model = SentenceTransformer("intfloat/multilingual-e5-small")

# ----------------------------
# Chunking helper
# ----------------------------
def chunk_text(text, max_chars=600):
    parts = text.split("\n")
    chunks, buffer = [], ""

    for line in parts:
        line = line.strip()
        if not line:
            continue

        if len(buffer) + len(line) + 1 <= max_chars:
            buffer += (" " + line) if buffer else line
        else:
            chunks.append(buffer)
            buffer = line

    if buffer:
        chunks.append(buffer)

    return chunks

# ----------------------------
# Read all .txt files
# ----------------------------
docs = []
sources = []

print("Reading government .txt files from /data ...")

for filename in os.listdir(DATA_DIR):
    if filename.lower().endswith(".txt"):
        fpath = os.path.join(DATA_DIR, filename)
        print(f"✔ Loading: {filename}")

        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = chunk_text(text)
        for ch in chunks:
            docs.append(ch)
            sources.append(filename)

print(f"Total chunks created: {len(docs)}")

# ----------------------------
# Generate embeddings
# ----------------------------
print("Embedding text...")

embeddings = embed_model.encode(
    docs,
    convert_to_numpy=True,
    normalize_embeddings=True
).astype("float32")

print("Embedding shape:", embeddings.shape)

# ----------------------------
# Create FAISS index
# ----------------------------
dimension = embeddings.shape[1]
faiss_index = faiss.IndexFlatIP(dimension)
faiss_index.add(embeddings)

faiss.write_index(faiss_index, OUTPUT_INDEX)
print("✔ Saved FAISS index:", OUTPUT_INDEX)

# ----------------------------
# Save metadata
# ----------------------------
meta = {
    "docs": docs,
    "sources": sources
}

with open(OUTPUT_META, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("✔ Saved metadata:", OUTPUT_META)
print("🎉 DONE! Real TN gov data successfully processed.")
