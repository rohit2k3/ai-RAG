# RAG API

## Setup

1) Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2) Set required environment variables (or put them in a `.env` file):

```bash
set OPENROUTER_API_KEY=your_key_here
```

Optional:

```bash
set RAG_EXCEL_PATH=MATRIX_Hierarchy_2026-03-09.xlsx
set RAG_FAISS_DIR=faiss_db
set OPENROUTER_MODEL=openai/gpt-oss-120b:free
```

3) Build the FAISS index (one-time or when the Excel changes):

```bash
python build_db.py
```

4) Start the API (loads the existing index):

```bash
uvicorn main:app --reload
```

## Usage

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Query:

```bash
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" -d "{\"query\":\"your question\",\"top_k\":5}"
```
