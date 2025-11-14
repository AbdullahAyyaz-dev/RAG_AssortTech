# embeddings.py
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import os

FAISS_INDEX_PATH = "assorttech_index.faiss"
TEXTS_PATH = "assorttech_texts.json"
SCRAPED_FILE = "scraped_data.json"
EMBED_MODEL = "intfloat/e5-large-v2"

def clean_and_deduplicate_texts(data):
    """Remove duplicates, empty strings, and trivial cookie/privacy text."""
    cleaned = []
    seen = set()
    for line in data:
        text = line.strip()
        if not text:
            continue
        if "cookie" in text.lower() or "privacy" in text.lower():
            continue
        if text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
    return cleaned

def generate_embeddings():
    print("[+] Loading scraped data...")
    if not os.path.exists(SCRAPED_FILE):
        raise FileNotFoundError(f"{SCRAPED_FILE} not found. Please run scraping first.")

    with open(SCRAPED_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[i] Original text chunks: {len(data)}")

    cleaned_texts = clean_and_deduplicate_texts(data)
    print(f"[✓] Filtered unique chunks: {len(cleaned_texts)}")

    print(f"[+] Loading embedding model '{EMBED_MODEL}'...")
    model = SentenceTransformer(EMBED_MODEL, device="cpu")

    embeddings = model.encode(
        cleaned_texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        batch_size=16,
    )

    print("[+] Building FAISS index...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(TEXTS_PATH, "w", encoding="utf-8") as f:
        json.dump(cleaned_texts, f, ensure_ascii=False, indent=2)

    print(f"[✓] Saved FAISS index to '{FAISS_INDEX_PATH}' and texts to '{TEXTS_PATH}'.")

if __name__ == "__main__":
    generate_embeddings()

# -----------------------


















'''
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def clean_and_deduplicate(data):
    """Remove duplicates and boilerplate text (but keep short lines)."""
    seen = set()
    filtered = []
    skip_keywords = ["cookie", "privacy", "close", "open", "policy", "©", "copyright"]

    for text in data:
        text = text.strip()
        if not text:
            continue
        # remove boilerplate text
        if any(kw in text.lower() for kw in skip_keywords):
            continue
        # remove duplicates
        if text not in seen:
            seen.add(text)
            filtered.append(text)
    return filtered

print("[+] Loading scraped data...")
with open("scraped_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"[i] Original text chunks: {len(data)}")
data = clean_and_deduplicate(data)
print(f"[✓] Filtered unique chunks: {len(data)}")

# --- Generate embeddings ---
model = SentenceTransformer("intfloat/e5-large-v2")
print("[+] Generating embeddings...")
embeddings = model.encode(data, convert_to_numpy=True, show_progress_bar=True)

# --- Build FAISS index ---
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# --- Save files ---
faiss.write_index(index, "assorttech_index.faiss")
with open("assorttech_texts.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"[✓] Saved FAISS index and {len(data)} cleaned text entries.")



'''



