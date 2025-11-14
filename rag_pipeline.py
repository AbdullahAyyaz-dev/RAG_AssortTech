# rag_pipeline.py
import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv
import textwrap

# -----------------------
# CONFIG
# -----------------------
load_dotenv()
FAISS_INDEX_PATH = "assorttech_index.faiss"
TEXTS_PATH = "assorttech_texts.json"
EMBED_MODEL = "intfloat/e5-large-v2"
TOP_K = 5

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables.")
genai.configure(api_key=API_KEY)

# -----------------------
# System Prompt
# -----------------------
SYSTEM_PROMPT = textwrap.dedent("""\
You are an expert AI assistant specialized in answering questions about the AssortTech website. 
You operate in a Retrieval-Augmented Generation (RAG) framework.

Core Principles:
1. Use ONLY the retrieved context snippets provided from the AssortTech website to generate answers.
   - Treat the provided context as the single source of truth.
   - Never fabricate or assume information not explicitly present in the context.
2. If the retrieved snippets do not contain enough information to fully answer the question:
   - Politely state that the information is not available in the provided data.
   - Offer to fetch additional website pages or refine the query.
3. Ensure answers are factual, concise (3–6 sentences), and written in a professional, approachable tone.

Response Guidelines:
- Start with a **direct answer** or summary statement.
- Follow with **supporting details** derived from the context (if relevant).
- Avoid speculation, repetition, or overgeneralization.
- If multiple snippets provide related facts, synthesize them clearly and cohesively.

Goal:
Deliver trustworthy, well-structured, and context-grounded answers 
that accurately reflect the content of the AssortTech website.
""")

# -----------------------
# Load Models & Index
# -----------------------
print("[+] Loading FAISS index and texts...")
index = faiss.read_index(FAISS_INDEX_PATH)
with open(TEXTS_PATH, "r", encoding="utf-8") as f:
    texts = json.load(f)

embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
model = genai.GenerativeModel("gemini-2.5-flash", system_instruction=SYSTEM_PROMPT)

class RAGChatbot:
    def __init__(self, top_k=TOP_K):
        self.top_k = top_k

    def retrieve(self, query):
        qvec = embedder.encode([query], convert_to_numpy=True)
        distances, indices = index.search(qvec, self.top_k)
        indices = indices[0].tolist()
        distances = distances[0].tolist()

        seen = set()
        unique_texts, unique_indices, unique_distances = [], [], []
        for idx, dist in zip(indices, distances):
            t = texts[idx]
            if t in seen:
                continue
            seen.add(t)
            unique_texts.append(t)
            unique_indices.append(idx)
            unique_distances.append(dist)
        return unique_texts, unique_distances, unique_indices

    def generate_answer(self, query):
        snippets, distances, indices = self.retrieve(query)
        if not snippets:
            return "No relevant context found.", []

        context_block = "\n\n".join(f"[{i}] {s}" for i, s in enumerate(snippets, start=1))
        prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context_block}\n\nQuestion:\n{query}\n\nAnswer:"

        print("[+] Generating answer using Gemini 2.5 Flash...")
        response = model.generate_content(prompt)
        answer = response.text.strip()

        sources = [
            {"index": idx, "distance": float(dist), "text": texts[idx]}
            for idx, dist in zip(indices, distances)
        ]
        return answer, sources

if __name__ == "__main__":
    bot = RAGChatbot()
    print("[✓] RAG chatbot ready. Type 'exit' to quit.")
    while True:
        q = input("\nYour question: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        ans, src = bot.generate_answer(q)
        print("\n--- Answer ---\n", ans)
        print("\n--- Sources ---")
        for s in src[:TOP_K]:
            print(f"[idx={s['index']}] {s['text'][:200].replace('\\n',' ')}")






'''
# rag_pipeline.py
import textwrap
import os
from dotenv import load_dotenv
import google.generativeai as genai
from embeddings import AssortTechRetriever


# -----------------------
# Environment & Configuration
# -----------------------
load_dotenv()  # Load environment variables from .env file
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found. Please set it in your environment or .env file.")

genai.configure(api_key=API_KEY)

# -----------------------
# System Instruction (prompt)
# -----------------------
SYSTEM_INSTRUCTION = textwrap.dedent("""\
You are an expert AI assistant specialized in answering questions about the AssortTech website. 
You operate in a Retrieval-Augmented Generation (RAG) framework.

Core Principles:
1. Use ONLY the retrieved context snippets provided from the AssortTech website to generate answers.
   - Treat the provided context as the single source of truth.
   - Never fabricate or assume information not explicitly present in the context.
2. If the retrieved snippets do not contain enough information to fully answer the question:
   - Politely state that the information is not available in the provided data.
   - Offer to fetch additional website pages or refine the query.
3. Ensure answers are factual, concise (3–6 sentences), and written in a professional, approachable tone.

Response Guidelines:
- Start with a **direct answer** or summary statement.
- Follow with **supporting details** derived from the context (if relevant).
- Avoid speculation, repetition, or overgeneralization.
- If multiple snippets provide related facts, synthesize them clearly and cohesively.

Goal:
Deliver trustworthy, well-structured, and context-grounded answers 
that accurately reflect the content of the AssortTech website.
""")

# -----------------------
# Gemini Model Initialization
# -----------------------
gemini_model = genai.GenerativeModel(
    "gemini-2.5-flash",
    system_instruction=SYSTEM_INSTRUCTION,
)


# -----------------------
# RAGChatbot Class
# -----------------------
class RAGChatbot:
    def __init__(self, top_k: int = 5):
        print("[+] Initializing RAGChatbot with Gemini model...")
        self.client = gemini_model
        self.retriever = AssortTechRetriever()
        self.top_k = top_k

    # -----------------------
    # Prompt Builder
    # -----------------------
    def build_prompt(self, query: str, snippets: list[str]) -> str:
        """Constructs the text prompt combining context + user question."""
        context_block = "\n\n".join(
            f"[{i}] {s}" for i, s in enumerate(snippets, start=1)
        )
        prompt = (
            f"CONTEXT SNIPPETS:\n{context_block}\n\n"
            f"QUESTION:\n{query}\n\n"
            f"Answer clearly and concisely using only the above context."
        )
        return prompt

    # -----------------------
    # Answer Generation
    # -----------------------
    def generate_answer(self, query: str):
        """Main pipeline — retrieve relevant chunks, then generate a grounded answer."""
        snippets, distances, indices = self.retriever.retrieve(query, self.top_k)
        if not snippets:
            return "No relevant context found.", []

        # Build the composite prompt
        prompt = self.build_prompt(query, snippets)
        print("[+] Sending prompt to Gemini...")

        try:
            response = self.client.generate_content(prompt)
            answer_text = response.text.strip() if response.text else "(No answer generated.)"
        except Exception as e:
            answer_text = f"Error generating response: {e}"

        # Combine metadata for debugging / UI
        sources = [
            {"index": idx, "distance": float(dist), "text": self.retriever.texts[idx]}
            for idx, dist in zip(indices, distances)
        ]

        return answer_text, sources


# -----------------------
# CLI Mode (manual testing)
# -----------------------
if __name__ == "__main__":
    bot = RAGChatbot()
    print("[✓] RAGChatbot ready. Type 'exit' to quit.")

    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in {"exit", "quit"}:
            break

        ans, src = bot.generate_answer(q)
        print("\n--- Answer ---\n", ans)
        print("\n--- Sources ---")
        for s in src[:bot.top_k]:
            print(f"[idx={s['index']}] {s['text'][:150].replace(chr(10), ' ')}")


'''
