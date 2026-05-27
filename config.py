import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from the current directory
load_dotenv()

class Config:
    # Environment mode (cloud vs local)
    EMBEDDING_MODE = os.getenv("EMBEDDING_MODE", "cloud").lower()
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
    
    # API Keys
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    
    # Model configuration
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "llama3")
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    
    # Qdrant local Vector DB configuration
    QDRANT_STORAGE_PATH = os.getenv("QDRANT_STORAGE_PATH", "./qdrant_db")
    QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "rag_collection")
    
    # Chunking Defaults
    DEFAULT_CHUNK_SIZE = int(os.getenv("DEFAULT_CHUNK_SIZE", "1000"))
    DEFAULT_CHUNK_OVERLAP = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "200"))
    
    # Retrieval Defaults
    DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))
    DEFAULT_USE_HYBRID = os.getenv("DEFAULT_USE_HYBRID", "true").lower() in ("true", "1", "yes")
    DEFAULT_USE_RERANKER = os.getenv("DEFAULT_USE_RERANKER", "true").lower() in ("true", "1", "yes")
    
    # Directory paths
    BASE_DIR = Path(__file__).resolve().parent
    UPLOAD_DIR = BASE_DIR / "temp_uploads"
    
    # Ensure upload directory exists
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    @classmethod
    def validate(cls):
        """Validate crucial configurations."""
        if cls.EMBEDDING_MODE == "cloud" or cls.LLM_PROVIDER == "gemini":
            if not cls.GEMINI_API_KEY:
                # We won't crash, but we will print a warning so the system or developer knows
                print("[WARNING] GEMINI_API_KEY is not set. Cloud embedding or generation will fail if invoked.")
