import json
import requests
from typing import List, Dict, Any
from config import Config

class AnswerGenerator:
    """
    Handles prompt synthesis and LLM generation.
    Supports:
    1. Google Gemini API (via official google-genai SDK)
    2. Local Ollama API (via direct HTTP connection - no library dependencies)
    """
    def __init__(self):
        self.provider = Config.LLM_PROVIDER
        self.client = None

        if self.provider == "gemini":
            if not Config.GEMINI_API_KEY:
                raise ValueError("GEMINI_API_KEY is required for the 'gemini' provider.")
            from google import genai
            self.client = genai.Client(api_key=Config.GEMINI_API_KEY)
            print(f"[INFO] AnswerGenerator initialized using Gemini model: {Config.GEMINI_MODEL}")
        elif self.provider == "local":
            print(f"[INFO] AnswerGenerator initialized in Local Mode using Ollama model: {Config.LOCAL_LLM_MODEL}")
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}. Must be 'gemini' or 'local'.")

    def _build_prompt(self, query: str, contexts: List[str]) -> str:
        """Constructs a production-grade context-aware system instruction prompt."""
        formatted_context = "\n\n".join(
            f"--- Context Block {idx + 1} ---\n{text}" 
            for idx, text in enumerate(contexts)
        )

        prompt = f"""You are a precise and helpful AI research assistant equipped with a Retrieval-Augmented Generation (RAG) system.
Your goal is to answer the user's question accurately using ONLY the provided verified context blocks.

CONSTRAINTS:
1. Ground your answer strictly on the provided context blocks. Do not assume or extrapolate facts not present in the context.
2. If the context does not contain enough information to answer the question, state clearly: "I cannot find the answer in the provided documents." Do not try to make up or guess an answer.
3. Keep your response clear, structured, and factual.
4. When stating a fact retrieved from a specific context block, cite it by placing the source file name in brackets at the end of the sentence, for example: [document.pdf] or [notes.txt].

----------------------
VERIFIED CONTEXT BLOCKS:
{formatted_context}
----------------------

USER QUESTION:
{query}

FACTUAL CITATION-BACKED ANSWER:
"""
        return prompt

    def generate_answer(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Synthesizes the final answer using the chosen LLM provider.
        """
        if not retrieved_chunks:
            return {
                "answer": "No relevant documents found. Please upload documents to the database first.",
                "sources": []
            }

        # Extract text blocks and document source mapping
        contexts = [c["text"] for c in retrieved_chunks]
        sources = list(set([c["metadata"]["source"] for c in retrieved_chunks if "source" in c["metadata"]]))
        
        prompt = self._build_prompt(query, contexts)

        if self.provider == "gemini":
            try:
                response = self.client.models.generate_content(
                    model=Config.GEMINI_MODEL,
                    contents=prompt
                )
                answer = response.text
            except Exception as e:
                print(f"[ERROR] Gemini generation failed: {e}")
                answer = f"Error generating answer via Gemini API: {str(e)}"
        
        elif self.provider == "local":
            try:
                url = f"{Config.OLLAMA_BASE_URL}/api/generate"
                payload = {
                    "model": Config.LOCAL_LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3
                    }
                }
                
                response = requests.post(url, json=payload, timeout=60)
                if response.status_code == 200:
                    answer = response.json().get("response", "")
                else:
                    answer = f"Ollama returned error status code: {response.status_code}. Response: {response.text}"
            except Exception as e:
                print(f"[ERROR] Ollama generation failed: {e}")
                answer = f"Ollama local generation failed. Please verify that Ollama is running and has the '{Config.LOCAL_LLM_MODEL}' model installed. Error: {str(e)}"

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks
        }
