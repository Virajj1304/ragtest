import os
import shutil
from typing import Optional
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import Config
from document_processor import DocumentProcessor
from embeddings import EmbeddingsManager
from vector_store import QdrantVectorStore
from retrieval import HybridRetriever
from generator import AnswerGenerator

# Initialize FastAPI application
app = FastAPI(
    title="Premium RAG Application Dashboard",
    description="FastAPI Backend + Interactive Glassmorphic Frontend",
    version="1.0.0"
)

# Global instances (initialized on startup)
components = {
    "embeddings_manager": None,
    "vector_store": None,
    "retriever": None,
    "generator": None
}

def init_components():
    """Initializes/Reloads all RAG system components according to configuration."""
    Config.validate()
    
    # Initialize embedding manager first
    try:
        embeddings_manager = EmbeddingsManager()
        components["embeddings_manager"] = embeddings_manager
        
        # Initialize vector store with correct dimension
        vector_store = QdrantVectorStore(dimension=embeddings_manager.dimension)
        components["vector_store"] = vector_store
        
        # Initialize retriever and generator
        components["retriever"] = HybridRetriever(vector_store, embeddings_manager)
        components["generator"] = AnswerGenerator()
        
        print("[SUCCESS] RAG system components loaded and ready.")
    except Exception as e:
        print(f"[FATAL] Failed to initialize RAG components: {e}")
        # We don't crash, but we register the error so the API can report it.
        components["error"] = str(e)

@app.on_event("startup")
async def startup_event():
    init_components()

# Pydantic models for request validation
class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = None
    use_hybrid: Optional[bool] = None
    use_reranker: Optional[bool] = None

class ConfigUpdateRequest(BaseModel):
    embedding_mode: Optional[str] = None
    llm_provider: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    local_llm_model: Optional[str] = None
    default_chunk_size: Optional[int] = None
    default_chunk_overlap: Optional[int] = None

# Helper dependency to ensure components are initialized
def get_components():
    if not components["embeddings_manager"] or not components["vector_store"]:
        err_msg = components.get("error", "Components not initialized.")
        raise HTTPException(
            status_code=500, 
            detail=f"RAG system is not properly configured. Error details: {err_msg}"
        )
    return components

@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    chunk_size: Optional[int] = Form(None),
    chunk_overlap: Optional[int] = Form(None),
    rag = Depends(get_components)
):
    """
    Accepts raw file uploads, processes text, chunks recursively,
    creates vector embeddings, and stores in the local Qdrant Vector database.
    """
    # 1. Save uploaded file to temp uploads directory
    temp_dir = Config.UPLOAD_DIR
    temp_file_path = temp_dir / file.filename

    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 2. Extract, chunk, and enrich text chunks
        c_size = chunk_size or Config.DEFAULT_CHUNK_SIZE
        c_overlap = chunk_overlap or Config.DEFAULT_CHUNK_OVERLAP
        
        print(f"[INFO] Upload received: {file.filename}. Processing with size={c_size}, overlap={c_overlap}...")
        processed_chunks = DocumentProcessor.process_document(
            temp_file_path,
            chunk_size=c_size,
            chunk_overlap=c_overlap
        )

        if not processed_chunks:
            raise HTTPException(status_code=400, detail="Document could not be parsed or contains no text.")

        # 3. Generate Vector Embeddings
        texts = [chunk["text"] for chunk in processed_chunks]
        vectors = rag["embeddings_manager"].embed_documents(texts)

        # 4. Upsert into local Qdrant DB
        rag["vector_store"].upsert_chunks(processed_chunks, vectors)

        return JSONResponse(
            status_code=200,
            content={
                "message": f"Successfully ingested {file.filename}",
                "chunks_created": len(processed_chunks),
                "filename": file.filename
            }
        )

    except Exception as e:
        print(f"[ERROR] Document processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion pipeline error: {str(e)}")
    finally:
        # Clean up temp file safely
        if temp_file_path.exists():
            os.remove(temp_file_path)

@app.post("/api/query")
async def query_pipeline(request: QueryRequest, rag = Depends(get_components)):
    """
    RAG Pipeline orchestrator:
    1. Hybrid dense/sparse search & Reciprocal Rank Fusion
    2. Optional Cross-Encoder reranking
    3. LLM synthesis & citation resolution
    """
    try:
        # Resolve parameters from request or fall back to system defaults
        top_k = request.top_k if request.top_k is not None else Config.DEFAULT_TOP_K
        use_hybrid = request.use_hybrid if request.use_hybrid is not None else Config.DEFAULT_USE_HYBRID
        use_reranker = request.use_reranker if request.use_reranker is not None else Config.DEFAULT_USE_RERANKER

        print(f"[INFO] Processing query: '{request.query}' with parameters: top_k={top_k}, hybrid={use_hybrid}, reranker={use_reranker}")

        # Retrieve context passages
        retrieved_chunks = rag["retriever"].search(
            query=request.query,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker
        )
        
        # Synthesize answer using generator
        response = rag["generator"].generate_answer(request.query, retrieved_chunks)
        return JSONResponse(status_code=200, content=response)
        
    except Exception as e:
        print(f"[ERROR] RAG query pipeline failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@app.get("/api/documents")
async def list_documents(rag = Depends(get_components)):
    """Lists unique document filenames stored in the database."""
    try:
        docs = rag["vector_store"].get_all_document_names()
        return JSONResponse(status_code=200, content={"documents": docs})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/documents/{filename}")
async def delete_document(filename: str, rag = Depends(get_components)):
    """Deletes all vector points associated with a specific file."""
    try:
        rag["vector_store"].delete_document(filename)
        return JSONResponse(status_code=200, content={"message": f"Successfully deleted {filename}"})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/reset")
async def reset_database(rag = Depends(get_components)):
    """Resets/wipes the entire local collection database."""
    try:
        rag["vector_store"].reset_database()
        return JSONResponse(status_code=200, content={"message": "Vector database reset completed."})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/config")
async def get_system_config():
    """Retrieves current application settings."""
    return JSONResponse(
        status_code=200,
        content={
            "embedding_mode": Config.EMBEDDING_MODE,
            "llm_provider": Config.LLM_PROVIDER,
            "gemini_api_key_set": bool(Config.GEMINI_API_KEY),
            "gemini_model": Config.GEMINI_MODEL,
            "local_llm_model": Config.LOCAL_LLM_MODEL,
            "ollama_base_url": Config.OLLAMA_BASE_URL,
            "local_embedding_model": Config.LOCAL_EMBEDDING_MODEL,
            "default_chunk_size": Config.DEFAULT_CHUNK_SIZE,
            "default_chunk_overlap": Config.DEFAULT_CHUNK_OVERLAP,
        }
    )

@app.post("/api/config")
async def update_system_config(req: ConfigUpdateRequest):
    """Updates configuration parameters dynamically on-the-fly."""
    try:
        if req.embedding_mode is not None:
            Config.EMBEDDING_MODE = req.embedding_mode.lower()
            os.environ["EMBEDDING_MODE"] = Config.EMBEDDING_MODE
        if req.llm_provider is not None:
            Config.LLM_PROVIDER = req.llm_provider.lower()
            os.environ["LLM_PROVIDER"] = Config.LLM_PROVIDER
        if req.gemini_api_key is not None:
            Config.GEMINI_API_KEY = req.gemini_api_key
            os.environ["GEMINI_API_KEY"] = Config.GEMINI_API_KEY
        if req.gemini_model is not None:
            Config.GEMINI_MODEL = req.gemini_model
            os.environ["GEMINI_MODEL"] = Config.GEMINI_model
        if req.local_llm_model is not None:
            Config.LOCAL_LLM_MODEL = req.local_llm_model
            os.environ["LOCAL_LLM_MODEL"] = Config.LOCAL_LLM_MODEL
        if req.default_chunk_size is not None:
            Config.DEFAULT_CHUNK_SIZE = req.default_chunk_size
            os.environ["DEFAULT_CHUNK_SIZE"] = str(Config.DEFAULT_CHUNK_SIZE)
        if req.default_chunk_overlap is not None:
            Config.DEFAULT_CHUNK_OVERLAP = req.default_chunk_overlap
            os.environ["DEFAULT_CHUNK_OVERLAP"] = str(Config.DEFAULT_CHUNK_OVERLAP)

        # Re-initialize core components with the new configuration
        init_components()

        return JSONResponse(status_code=200, content={"message": "System configuration updated successfully."})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update configuration: {str(e)}")

# Fallback dashboard GUI loader
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serves the premium single-page web app dashboard directly."""
    index_path = Path(__file__).resolve().parent / "templates" / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Index template not found.")
    
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()
