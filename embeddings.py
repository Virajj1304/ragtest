import numpy as np
from typing import List, Union
from config import Config

class EmbeddingsManager:
    """
    Unified manager for creating vector embeddings, supporting both:
    1. Google Gemini Embeddings (via API)
    2. Local HuggingFace Embeddings (via sentence-transformers running 100% locally)
    """
    def __init__(self):
        self.mode = Config.EMBEDDING_MODE
        self.client = None
        self.local_model = None
        self.dimension = 768  # Default for Gemini text-embedding-004

        if self.mode == "cloud":
            if not Config.GEMINI_API_KEY:
                raise ValueError("GEMINI_API_KEY environment variable is required when EMBEDDING_MODE is 'cloud'")
            
            # Lazily import google.genai so local installation doesn't strictly require it if not used
            from google import genai
            self.client = genai.Client(api_key=Config.GEMINI_API_KEY)
            self.dimension = 768
            print("[INFO] EmbeddingsManager initialized in 'cloud' mode using Gemini text-embedding-004.")
            
        elif self.mode == "local":
            # Lazily import sentence_transformers
            from sentence_transformers import SentenceTransformer
            model_name = Config.LOCAL_EMBEDDING_MODEL
            print(f"[INFO] Initializing local HuggingFace embedding model: {model_name}...")
            self.local_model = SentenceTransformer(model_name)
            # Determine dimensions automatically
            sample_embedding = self.local_model.encode("hello world")
            self.dimension = len(sample_embedding)
            print(f"[INFO] EmbeddingsManager initialized in 'local' mode. Dimension size: {self.dimension}")
            
        else:
            raise ValueError(f"Unknown EMBEDDING_MODE: {self.mode}. Must be 'cloud' or 'local'.")

    def embed_query(self, text: str) -> List[float]:
        """Generate embedding for a single query string."""
        if self.mode == "cloud":
            response = self.client.models.embed_content(
                model="text-embedding-004",
                contents=text
            )
            return response.embeddings[0].values
        else:
            embedding = self.local_model.encode(text)
            return embedding.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of document strings (with batch optimization)."""
        if not texts:
            return []

        if self.mode == "cloud":
            # Gemini models.embed_content accepts a list of texts
            # Handle API rate-limiting or large batches by chunking them in small blocks (e.g., 20 at a time)
            batch_size = 20
            all_embeddings = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                response = self.client.models.embed_content(
                    model="text-embedding-004",
                    contents=batch
                )
                all_embeddings.extend([emb.values for emb in response.embeddings])
            return all_embeddings
        else:
            embeddings = self.local_model.encode(texts, show_progress_bar=False)
            return embeddings.tolist()
