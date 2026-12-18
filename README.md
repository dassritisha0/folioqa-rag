# RAG-Based Document Q&A System

An end-to-end, production-oriented **Retrieval-Augmented Generation (RAG)** chatbot for answering questions over PDFs and internal documentation with **page-level source citations**, **pluggable embeddings & vector databases** (FAISS, ChromaDB, Pinecone, or built-in local NumPy store), **multi-provider LLM support** (OpenAI, Google Gemini, Ollama, or offline extractive mode), and an **automated evaluation suite** (Hit@K, MRR, Faithfulness, Citation Coverage, Abstention Accuracy).

---

## Architecture Overview

```
  PDFs / MD / TXT
        │
        ▼
  [Ingestion & Chunking]  ──►  Metadata: source, page, chunk_id
        │
        ▼
  [Embedding Model]       ──►  OpenAI / Gemini / SentenceTransformers / Local TF-IDF
        │
        ▼
  [Vector Database]       ──►  FAISS / ChromaDB / Pinecone / Local NumPy
        │
  User Question ──► [Embed Query] ──► [Top-K Semantic Search + Threshold]
                                              │
                                              ▼
                                    [Grounded LLM Prompt]
                                    (with inline [1], [2] citations)
                                              │
                                              ▼
                                    Answer + Source Citations + Confidence
                                              │
                                              ▼
                                    [Evaluation Harness]
                             (Hit@K, MRR, Faithfulness, Citations)
```

---

## Quick Start

### 1. Run Immediately (Zero-API-Key Local Mode)
Your workspace already includes `pypdf`, `reportlab`, `scikit-learn`, `numpy`, `fastapi`, and `uvicorn`.

Generate the sample enterprise PDFs and index them:
```powershell
python cli.py setup-samples
python cli.py ingest
```

Ask a question via CLI:
```powershell
python cli.py ask "How many days of annual paid leave do full-time employees get?"
```

Run the automated RAG evaluation suite:
```powershell
python cli.py evaluate
```

Start the Web Chatbot & Evaluation Dashboard:
```powershell
python -m uvicorn app.server:app --reload --port 8000
```
Then open `http://localhost:8000` in your browser.

---

### 2. Enable Cloud LLMs & Vector Databases (Optional)
Copy `.env.example` to `.env` and configure the providers you want:

```ini
# Embedding provider: local_tfidf | openai | gemini | sentence_transformers
EMBEDDING_PROVIDER=openai

# Vector store: numpy | faiss | chroma | pinecone
VECTOR_STORE=faiss

# LLM provider: local_extractive | openai | gemini | ollama
LLM_PROVIDER=openai

OPENAI_API_KEY=sk-...
# GEMINI_API_KEY=...
# PINECONE_API_KEY=...
# PINECONE_INDEX_HOST=https://...
```

To install optional vector DB / LLM SDK packages:
```powershell
pip install -r requirements-optional.txt
```

---

## Project Structure

```
├── app/
│   ├── server.py              # FastAPI REST API + static UI server
│   └── static/
│       └── index.html         # Interactive Chatbot & Eval Dashboard UI
├── data/
│   └── sample_docs/           # Generated enterprise PDFs & Markdown docs
├── eval/
│   └── eval_dataset.json      # Ground-truth Q&A pairs + out-of-scope tests
├── src/
│   └── rag/
│       ├── config.py          # Environment-driven configuration
│       ├── models.py          # Typed dataclasses (DocumentChunk, Citation, etc.)
│       ├── ingestion.py       # PDF/MD/TXT loading & overlap chunking
│       ├── embeddings.py      # OpenAI, Gemini, SentenceTransformers, TF-IDF
│       ├── vector_store.py    # FAISS, ChromaDB, Pinecone, NumPy stores
│       ├── llm.py             # OpenAI, Gemini, Ollama, Local Extractive
│       ├── pipeline.py        # Orchestrator: retrieve -> threshold -> cite -> answer
│       ├── evaluator.py       # Retrieval + Generation + LLM-Judge evaluation
│       └── sample_generator.py# Generates sample enterprise PDFs via ReportLab
├── tests/
│   └── test_rag_system.py     # Unit & integration tests (unittest)
├── cli.py                     # CLI for ingest, ask, chat, evaluate
├── requirements.txt           # Core dependencies
├── requirements-optional.txt  # Optional FAISS, ChromaDB, Pinecone, ST
└── .env.example               # Configuration template
```
