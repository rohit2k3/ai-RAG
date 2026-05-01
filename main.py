import os
from typing import Optional

# import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
# from langchain_core.documents import Document
# from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

APP_TITLE = "RAG API"
EXCEL_PATH = os.getenv("RAG_EXCEL_PATH", "MATRIX_Hierarchy_2026-03-09.xlsx")
FAISS_DIR = os.getenv("RAG_FAISS_DIR", "faiss_db")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b:free")

app = FastAPI(title=APP_TITLE)

_vectorstore: Optional[FAISS] = None


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


def _load_vectorstore() -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
    return FAISS.load_local(
        FAISS_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def _ask_llm(prompt: str) -> str:
    if not OPENROUTER_API_KEY:
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY is not set")

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": OPENROUTER_MODEL,
            "messages": [
                {"role": "user", "content": prompt}
            ],
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _rag_query(query: str, top_k: int) -> str:
    if _vectorstore is None:
        raise HTTPException(status_code=503, detail="Vectorstore is not ready")

    docs = _vectorstore.similarity_search(query, k=top_k)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
    Answer ONLY from the context below.
    If not found, say 'Not found'.

    Context:
    {context}

    Question: {query}
    """
    return _ask_llm(prompt)


@app.on_event("startup")
def startup() -> None:
    global _vectorstore
    try:
        _vectorstore = _load_vectorstore()
    except Exception:
        _vectorstore = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "vectorstore_ready": _vectorstore is not None,
    }


@app.post("/query")
def query(payload: QueryRequest) -> dict:
    if payload.top_k < 1 or payload.top_k > 20:
        raise HTTPException(status_code=400, detail="top_k must be 1-20")

    answer = _rag_query(payload.query, payload.top_k)
    return {"answer": answer}