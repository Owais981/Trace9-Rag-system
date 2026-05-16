"""
Data Loader Module — JSON version for IOTA RAG Corpus
"""

import json
import os
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DataLoader:

    def __init__(self, file_path: str):
        self.file_path = file_path

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,
            length_function=len,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    # ---------------------------
    # LOAD JSON FILE
    # ---------------------------
    def load_data(self) -> List[Dict]:
        """Load raw JSON corpus"""

        if not os.path.exists(self.file_path):
            print(f"✗ File not found: {self.file_path}")
            return []

        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            print(f"✓ Loaded {len(data)} documents from JSON")
            return data
        except Exception as e:
            print(f"✗ Error loading JSON: {e}")
            return []

    # ---------------------------
    # SPLIT ONE DOC INTO CHUNKS
    # ---------------------------
    def split_document(self, doc: Dict) -> List[Dict]:
        """Split a single JSON document's content into chunks"""

        content = doc.get("content", "").strip()
        if not content or len(content) < 40:
            return []

        chunks = self.text_splitter.split_text(content)

        result = []
        for i, chunk in enumerate(chunks):
            chunk = chunk.strip()
            if not chunk or len(chunk) < 40:
                continue
            result.append({
                "content":  chunk,
                "chunk_id": f"{doc['doc_id']}_{i}",
                "source":   doc.get("doc_id", "unknown"),
                "title":    doc.get("title", ""),
                "product":  doc.get("product", ""),
                "category": doc.get("category", ""),
                "tags":     ", ".join(doc.get("tags", []))
            })

        return result

    # ---------------------------
    # FULL PIPELINE
    # ---------------------------
    def process(self) -> List[Dict]:
        """Load JSON → Split each doc → Return all chunks"""

        print("\n📂 Loading JSON knowledge base...")

        raw_docs = self.load_data()
        if not raw_docs:
            return []

        print("✂️  Splitting documents into chunks...")

        all_chunks = []
        for doc in raw_docs:
            chunks = self.split_document(doc)
            all_chunks.extend(chunks)

        print(f"✓ Ready: {len(all_chunks)} chunks from {len(raw_docs)} documents\n")
        return all_chunks