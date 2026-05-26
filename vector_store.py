import os
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from config import Config

class QdrantVectorStore:
    """
    Handles local persistent vector storage using Qdrant client.
    Runs 100% on-disk (no server/Docker required!) under the QDRANT_STORAGE_PATH.
    """
    def __init__(self, dimension: int):
        self.collection_name = Config.QDRANT_COLLECTION_NAME
        self.dimension = dimension
        
        # Initialize client in local on-disk storage mode
        storage_path = Config.QDRANT_STORAGE_PATH
        print(f"[INFO] Initializing persistent local Qdrant database at: {storage_path}")
        self.client = QdrantClient(path=storage_path)

        # Create collection if it does not exist
        if not self.client.collection_exists(self.collection_name):
            print(f"[INFO] Creating Qdrant collection '{self.collection_name}' with size {self.dimension}...")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
            )
        else:
            print(f"[INFO] Connected to existing Qdrant collection: {self.collection_name}")

    def upsert_chunks(self, chunks: List[Dict[str, Any]], vectors: List[List[float]]):
        """
        Upserts document chunks with their corresponding vectors and rich metadata payload into Qdrant.
        """
        if not chunks:
            return
            
        points = []
        for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
            payload = {
                "text": chunk["text"],
                "source": chunk["metadata"]["source"],
                "file_type": chunk["metadata"]["file_type"],
                "chunk_id": chunk["metadata"]["chunk_id"],
                "sequence_number": chunk["metadata"]["sequence_number"],
                "total_chunks": chunk["metadata"]["total_chunks"],
            }
            
            # Create a point struct using the index or a unique integer / string ID
            # Let's generate a stable hash/unique ID from the chunk_id string
            point_id = chunk["id"]
            
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        print(f"[INFO] Successfully upserted {len(points)} chunks to Qdrant.")

    def search(self, query_vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Performs semantic cosine similarity search in Qdrant.
        """
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            with_payload=True,
            limit=top_k
        ).points
        
        formatted_results = []
        for r in results:
            payload = r.payload or {}
            formatted_results.append({
                "id": r.id,
                "text": payload.get("text", ""),
                "score": r.score,
                "metadata": {
                    "source": payload.get("source", ""),
                    "file_type": payload.get("file_type", ""),
                    "chunk_id": payload.get("chunk_id", ""),
                    "sequence_number": payload.get("sequence_number", 0),
                    "total_chunks": payload.get("total_chunks", 0),
                }
            })
            
        return formatted_results

    def get_all_document_names(self) -> List[str]:
        """
        Retrieves names of all unique source documents indexed in the database.
        """
        # We can scroll through all points and extract unique source payloads
        # Limit to 10,000 documents for safety
        scroll_results = self.client.scroll(
            collection_name=self.collection_name,
            limit=10000,
            with_payload=True,
            with_vectors=False
        )[0]
        
        sources = set()
        for point in scroll_results:
            payload = point.payload or {}
            if "source" in payload:
                sources.add(payload["source"])
                
        return list(sources)

    def delete_document(self, source_name: str):
        """
        Deletes all chunks associated with a specific source filename.
        """
        from qdrant_client.models import FieldCondition, MatchValue, Filter
        
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="source",
                        match=MatchValue(value=source_name)
                    )
                ]
            )
        )
        print(f"[INFO] Deleted all vectors and payloads for document: {source_name}")
        
    def reset_database(self):
        """
        Clears the collection entirely.
        """
        self.client.delete_collection(self.collection_name)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
        )
        print("[INFO] Reset vector database collection successfully.")
