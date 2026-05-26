# 🧬 Helix RAG Engine

A production-ready, fully-featured, and modular **Retrieval-Augmented Generation (RAG)** application. It features a visual, interactive glassmorphic web dashboard (built with **FastAPI** and modern CSS), hybrid dense/sparse search, local Cross-Encoder re-ranking, and dynamic chunking and database controls.

---

## Key Features

1. **Advanced Recursive Chunker**: Custom native Python recursive chunker splits raw documents (PDF, DOCX, TXT, MD, JSON) by paragraphs, lines, sentences, or word boundaries to preserve semantic cohesion.
2. **Hybrid Search Pipeline**: Combines dense vector similarity search (cosine distance) with sparse keyword search (BM25) using **Reciprocal Rank Fusion (RRF)**.
3. **Cross-Encoder Re-ranking**: Uses a highly optimized local deep learning model (`ms-marco-MiniLM-L-6-v2`) to re-score and re-rank context passages for maximum retrieval precision.
4. **Local on-disk Vector Database**: Integrates **Qdrant** in local storage mode (`qdrant_db/`), meaning **no external servers or Docker containers are required!**
5. **Multi-Model / Multi-Provider LLM Integration**: Support for:
   * **Google Gemini API** (via official `google-genai` SDK).
   * **Local Ollama Server** (connects directly to models like `llama3`, `gemma2`, etc.).
6. **Premium Web Dashboard**: Interactive, glassmorphic dark-theme Single Page Application (SPA) offering complete database management, dynamic slider controls for chunk sizes and retrieval counts, chat console with expandable citations, and dynamic API Key configuration.

---

## Directory Structure

```text
ragtest/
├── config.py              # Application settings and environment validation
├── document_processor.py  # File format parsers & recursive character chunker
├── embeddings.py          # Unified Google Gemini & Sentence-Transformer embeddings
├── vector_store.py        # Local on-disk Qdrant collection driver
├── retrieval.py           # Hybrid RRF search & Cross-Encoder re-ranking
├── generator.py           # Context formatting & LLM generation (Gemini/Ollama)
├── main.py                # FastAPI endpoints & static dashboard server
├── test_rag.py            # Standalone RAG pipeline test runner
├── pyproject.toml         # Dependencies and Python packaging
├── .env.example           # Environment template file
└── templates/
    └── index.html         # Premium single-page web dashboard
```

---

## How to Set Up and Run

### 1. Initialize Virtual Environment & Install Dependencies

From your terminal inside the `ragtest` directory, run:

```bash
# Propose running in PowerShell/Cmd:
python -m venv .venv
.venv\Scripts\activate
pip install .
```

### 2. Configure Credentials

Create a `.env` file (copied from `.env.example`) and fill in your Gemini API Key if you want to use the cloud capabilities:

```env
EMBEDDING_MODE=cloud
GEMINI_API_KEY=your_actual_gemini_api_key_here
LLM_PROVIDER=gemini
```

*Note: You can also paste your API Key directly inside the credentials card on the web UI on startup!*

### 3. Run standalone pipeline test

To make sure all local embedding models and Qdrant collections load correctly, execute:

```bash
python test_rag.py
```

This will automatically create a temporary research text, ingest it, chunk it, embed it, search it using hybrid formulas, compile a citation-backed LLM answer, and clean itself up!

### 4. Launch the Web Application

To run the web interface development server:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Once running, navigate your web browser to **`http://127.0.0.1:8000`** to interact with the premium research dashboard!
