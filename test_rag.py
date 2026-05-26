import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Ensure we can load local modules
sys.path.append(str(Path(__file__).resolve().parent))

from config import Config
from document_processor import DocumentProcessor
from embeddings import EmbeddingsManager
from vector_store import QdrantVectorStore
from retrieval import HybridRetriever
from generator import AnswerGenerator

def run_integration_test():
    print("=" * 60)
    print("Helix RAG Engine - Local Pipeline Integration Check")
    print("=" * 60)
    
    # 1. Load Configurations
    load_dotenv()
    Config.validate()
    
    print(f"Embedding Mode: {Config.EMBEDDING_MODE.upper()}")
    print(f"LLM Provider: {Config.LLM_PROVIDER.upper()}")
    
    # 2. Check API Key if needed
    if Config.EMBEDDING_MODE == "cloud" or Config.LLM_PROVIDER == "gemini":
        if not Config.GEMINI_API_KEY:
            print("[ERROR] GEMINI_API_KEY is not configured in .env. Skipping integration test.")
            return False

    # 3. Create a mock document for testing
    mock_file = Path("./sample_research.txt")
    mock_content = """
    HELIX PROJECT OVERVIEW
    The Helix project is a highly classified bioinformatics initiative developed by the Core Labs team.
    It was launched in October 2025 with the main goal of mapping complex sequence alignments of
    non-coding genomic structures using hybrid neural networks.
    
    KEY REVENUE AND FUNDING DETAILS
    The project received 12 million USD in initial seed funding from the Biological Sciences Foundation.
    It currently employs 14 full-time scientists, 4 ML engineers, and 2 systems researchers.
    The chief coordinator of the project is Dr. Elena Rostova, who previously led the GeneFlow platform.
    
    TECHNICAL IMPLEMENTATION
    The technology stack relies heavily on high-dimensional vector search algorithms and reciprocal
    rank fusion to cross-reference biological ontologies. The primary database runs locally on persistent
    on-disk vector collections, achieving query response times under 5 milliseconds.
    """
    
    with open(mock_file, "w", encoding="utf-8") as f:
        f.write(mock_content)
        
    print(f"[INFO] Created mock test document: {mock_file.name}")

    try:
        # 4. Initialize Core Components
        print("[INFO] Initializing embedding manager...")
        em = EmbeddingsManager()
        
        print("[INFO] Initializing vector store...")
        vs = QdrantVectorStore(dimension=em.dimension)
        
        print("[INFO] Initializing retrieval and answer generation modules...")
        retriever = HybridRetriever(vs, em)
        generator = AnswerGenerator()

        # 5. Process & Ingest mock document
        print("[INFO] Parsing and chunking test document...")
        chunks = DocumentProcessor.process_document(mock_file, chunk_size=300, chunk_overlap=50)
        print(f"[INFO] Created {len(chunks)} text chunks.")

        print("[INFO] Generating embeddings...")
        texts = [chunk["text"] for chunk in chunks]
        vectors = em.embed_documents(texts)
        
        print("[INFO] Indexing chunks in local Qdrant Vector database...")
        vs.upsert_chunks(chunks, vectors)

        # 6. Execute RAG Query
        test_query = "Who is the chief coordinator of the Helix project and how much seed funding did it receive?"
        print(f"\n[QUERY] Running Test Query: '{test_query}'")
        
        retrieved = retriever.search(test_query, top_k=2, use_hybrid=True, use_reranker=False)
        print(f"[RETRIEVAL] Retrieved {len(retrieved)} relevant chunks:")
        for idx, r in enumerate(retrieved):
            print(f"  Chunk #{idx+1} (Source: {r['metadata']['source']}): Score = {r['score']:.4f}")
            print(f"    Text: {r['text'][:120]}...")

        print("\n[GENERATION] Querying LLM generator...")
        answer = generator.generate_answer(test_query, retrieved)
        
        print("\n" + "=" * 40)
        print("FACTUAL CITATION-BACKED ANSWER:")
        print("=" * 40)
        print(answer["answer"])
        print("-" * 40)
        print(f"Sources cited: {answer['sources']}")
        print("=" * 40 + "\n")
        
        # 7. Cleanup
        print("[CLEANUP] Removing test document and cleaning test data...")
        vs.delete_document(mock_file.name)
        if mock_file.exists():
            mock_file.unlink()
            
        print("[SUCCESS] Local pipeline integration check passed successfully!")
        return True

    except Exception as e:
        print(f"\n[FATAL ERROR] Integration test pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        # Ensure cleanup of mock document if it exists
        if mock_file.exists():
            mock_file.unlink()
        return False

if __name__ == "__main__":
    run_integration_test()
