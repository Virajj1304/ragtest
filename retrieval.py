import re
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from embeddings import EmbeddingsManager
from vector_store import QdrantVectorStore

class HybridRetriever:
    """
    Implements advanced retrieval features:
    1. Hybrid Search (combines dense vector search & sparse BM25 keyword search)
    2. Reciprocal Rank Fusion (RRF) to blend dense/sparse ranking scores seamlessly
    3. Cross-Encoder Re-ranking (uses a local neural cross-encoder model to re-score matches)
    """
    def __init__(self, vector_store: QdrantVectorStore, embeddings_manager: EmbeddingsManager):
        self.vector_store = vector_store
        self.embeddings_manager = embeddings_manager
        self.cross_encoder = None
        self._initialized_reranker = False

    def _init_reranker(self):
        """Lazy load the Cross-Encoder model to save memory/startup time."""
        if self._initialized_reranker:
            return
            
        try:
            from sentence_transformers import CrossEncoder
            print("[INFO] Initializing local neural Cross-Encoder reranker (cross-encoder/ms-marco-MiniLM-L-6-v2)...")
            self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            print("[INFO] Reranker initialized successfully.")
        except Exception as e:
            print(f"[WARNING] Could not load local cross-encoder reranker ({e}). Falling back to standard ranking.")
            self.cross_encoder = None
        
        self._initialized_reranker = True

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple tokenizer that filters out non-alphabetic words and lowercases."""
        return [w.lower() for w in re.sub(r"[^\w\s]", "", text).split() if w.strip()]

    def _get_all_chunks(self) -> List[Dict[str, Any]]:
        """Fetch all chunks from Qdrant vector database for sparse indexing."""
        scroll_results = self.vector_store.client.scroll(
            collection_name=self.vector_store.collection_name,
            limit=10000, # Large batch capacity
            with_payload=True,
            with_vectors=False
        )[0]
        
        chunks = []
        for point in scroll_results:
            payload = point.payload or {}
            chunks.append({
                "id": point.id,
                "text": payload.get("text", ""),
                "metadata": {
                    "source": payload.get("source", ""),
                    "file_type": payload.get("file_type", ""),
                    "chunk_id": payload.get("chunk_id", ""),
                    "sequence_number": payload.get("sequence_number", 0),
                    "total_chunks": payload.get("total_chunks", 0),
                }
            })
        return chunks

    def search(self, query: str, top_k: int = 5, use_hybrid: bool = True, use_reranker: bool = True) -> List[Dict[str, Any]]:
        """
        Main search orchestrator integrating dense vector similarity, BM25 sparse search,
        RRF, and Cross-Encoder neural re-ranking.
        """
        # 1. DENSE SEARCH
        query_vector = self.embeddings_manager.embed_query(query)
        dense_results = self.vector_store.search(query_vector, top_k=top_k * 2)

        if not use_hybrid:
            # Simple dense retrieval only
            results = dense_results[:top_k]
        else:
            # 2. SPARSE SEARCH (BM25)
            all_chunks = self._get_all_chunks()
            if not all_chunks:
                return []

            # Tokenize corpus for BM25
            corpus = [self._tokenize(chunk["text"]) for chunk in all_chunks]
            tokenized_query = self._tokenize(query)

            # Build BM25 index and retrieve scores
            bm25 = BM25Okapi(corpus)
            bm25_scores = bm25.get_scores(tokenized_query)

            # Map chunk IDs to BM25 scores
            sparse_results = []
            for idx, chunk in enumerate(all_chunks):
                score = bm25_scores[idx]
                if score > 0:
                    # Deep copy of chunk metadata
                    c = chunk.copy()
                    c["score"] = score
                    sparse_results.append(c)

            # Sort sparse results by BM25 score
            sparse_results = sorted(sparse_results, key=lambda x: x["score"], reverse=True)[:top_k * 2]

            # 3. RECIPROCAL RANK FUSION (RRF)
            # Combine dense and sparse lists using RRF
            rrf_scores = {}
            chunk_lookup = {}
            k_rrf = 60 # Constant parameter for RRF formula

            # Assign points for dense ranking
            for rank, result in enumerate(dense_results):
                cid = result["id"]
                chunk_lookup[cid] = result
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k_rrf + rank + 1))

            # Assign points for sparse ranking
            for rank, result in enumerate(sparse_results):
                cid = result["id"]
                chunk_lookup[cid] = result
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k_rrf + rank + 1))

            # Sort fused candidates by RRF score
            fused_candidates_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k * 2]
            results = [chunk_lookup[cid] for cid, rrf_score in fused_candidates_ids]

        if not results:
            return []

        # 4. CROSS-ENCODER RERANKING
        if use_reranker:
            self._init_reranker()
            if self.cross_encoder:
                # Prepare query-passage pairs for scoring
                pairs = [[query, r["text"]] for r in results]
                rerank_scores = self.cross_encoder.predict(pairs)

                # Append rerank scores and sort
                for idx, r in enumerate(results):
                    # Store standard cosine score or sparse score inside metadata, set rank score as prime
                    r["original_score"] = r.get("score", 0.0)
                    r["score"] = float(rerank_scores[idx])

                results = sorted(results, key=lambda x: x["score"], reverse=True)

        return results[:top_k]
