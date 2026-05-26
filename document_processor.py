import os
import re
import json
import uuid
from typing import List, Dict, Any
from pathlib import Path
from pypdf import PdfReader
import docx2txt

class RecursiveTextSplitter:
    """
    A lightweight, robust, native text splitter that recursively splits text
    based on a hierarchy of separators (e.g., paragraphs, newlines, sentences, words)
    to keep semantic structures (like paragraphs or sentences) intact within chunk limits.
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    def split_text(self, text: str) -> List[str]:
        return self._split(text, self.separators)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            # Fallback: force split at chunk size if no separators left
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]

        separator = separators[0]
        next_separators = separators[1:]

        # Split text by current separator
        if separator == "":
            # Character by character split as absolute fallback
            splits = list(text)
        else:
            # Use regex to keep the separator (e.g., keeping punctuation for sentence splitters)
            if separator in [". ", "? ", "! "]:
                # Split but keep the punctuation attached
                escaped = re.escape(separator.strip())
                splits = re.split(f"({escaped})", text)
                # Recombine punctuation with sentences
                combined = []
                for i in range(0, len(splits) - 1, 2):
                    combined.append(splits[i] + splits[i+1])
                if len(splits) % 2 != 0:
                    combined.append(splits[-1])
                splits = [s for s in combined if s.strip()]
            else:
                splits = text.split(separator)

        chunks = []
        current_chunk = []
        current_len = 0

        for s in splits:
            s_len = len(s)
            
            # If a single split is larger than chunk_size, recursively split it with next level separators
            if s_len > self.chunk_size:
                # Flush current chunk first
                if current_chunk:
                    chunks.append(separator.join(current_chunk))
                    current_chunk = []
                    current_len = 0
                
                sub_splits = self._split(s, next_separators)
                chunks.extend(sub_splits)
                continue

            # Check if adding this split exceeds chunk_size
            if current_len + s_len + (len(separator) if current_chunk else 0) > self.chunk_size:
                if current_chunk:
                    chunks.append(separator.join(current_chunk))
                
                # Apply overlap: keep some elements from the end of current_chunk
                overlap_chunk = []
                overlap_len = 0
                for item in reversed(current_chunk):
                    if overlap_len + len(item) + (len(separator) if overlap_chunk else 0) <= self.chunk_overlap:
                        overlap_chunk.insert(0, item)
                        overlap_len += len(item) + len(separator)
                    else:
                        break
                
                current_chunk = overlap_chunk
                current_len = overlap_len

            current_chunk.append(s)
            current_len += s_len + (len(separator) if len(current_chunk) > 1 else 0)

        if current_chunk:
            chunks.append(separator.join(current_chunk))

        return [c.strip() for c in chunks if c.strip()]


class DocumentProcessor:
    """
    Parses various file types and splits them into enriched chunks with metadata.
    """
    @staticmethod
    def extract_text(file_path: Path) -> str:
        suffix = file_path.suffix.lower()
        
        if suffix == ".txt":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
                
        elif suffix == ".md":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
                
        elif suffix == ".pdf":
            reader = PdfReader(file_path)
            text_parts = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            return "\n\n".join(text_parts)
            
        elif suffix in [".docx", ".doc"]:
            return docx2txt.process(str(file_path))
            
        elif suffix == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return json.dumps(data, indent=2)
                
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    @classmethod
    def process_document(cls, file_path: Path, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Dict[str, Any]]:
        """
        Extracts text from file, chunks it recursively, and adds rich metadata.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        raw_text = cls.extract_text(file_path)
        splitter = RecursiveTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        text_chunks = splitter.split_text(raw_text)

        processed_chunks = []
        for idx, chunk in enumerate(text_chunks):
            chunk_metadata = {
                "source": file_path.name,
                "file_type": file_path.suffix.lower(),
                "chunk_id": f"{file_path.name}_chunk_{idx}",
                "sequence_number": idx,
                "total_chunks": len(text_chunks),
                "text_length": len(chunk),
            }
            
            processed_chunks.append({
                "id": str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_metadata["chunk_id"])),
                "text": chunk,
                "metadata": chunk_metadata
            })

        return processed_chunks
