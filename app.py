# app.py
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from rag_pipeline import RAGChatbot

app = FastAPI(title="AssortTech RAG API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

chatbot = RAGChatbot()

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    query = data.get("query", "").strip()
    if not query:
        return {"error": "Query cannot be empty."}

    answer, sources = chatbot.generate_answer(query)
    return {"answer": answer, "sources": sources}

@app.get("/")
async def root():
    return {"message": "AssortTech RAG Chatbot API is running!"}
