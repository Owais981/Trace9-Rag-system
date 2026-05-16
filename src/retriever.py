"""
Retriever — Fast FAISS-based document retrieval (FIXED)
"""

from typing import List, Dict
import numpy as np


class Retriever:
    """Ultra-fast retrieval with correct FAISS score handling"""

    def __init__(self, vector_store, embeddings_generator):
        self.vector_store      = vector_store
        self.embeddings_generator = embeddings_generator

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:

        query_embedding = self.embeddings_generator.generate_single_embedding(query)

        if query_embedding.size == 0:
            return []

        results = self.vector_store.search(query_embedding, n_results=top_k)

        if not results or "documents" not in results:
            return []

        docs      = results["documents"]
        distances = results.get("distances", [])
        metadatas = results.get("metadatas", [])

        # Flatten Chroma-style nested lists
        if docs and isinstance(docs[0], list):
            docs      = docs[0]
            distances = distances[0] if distances else []
            metadatas = metadatas[0] if metadatas else []

        retrieved = []

        for i, doc in enumerate(docs):

            raw = distances[i] if i < len(distances) else 0.0

            # ---------------------------------------------------
            # FAISS IndexFlatIP returns cosine similarity directly
            # (because embeddings are L2-normalized before insert)
            # Score range: 0.0 – 1.0  (higher = more similar)
            # DO NOT do 1 - score here!
            # ---------------------------------------------------
            similarity = float(raw)

            # Only filter out truly garbage matches (< 0.1)
            if similarity < 0.1:
                continue

            retrieved.append({
                "content":  doc,
                "score":    round(similarity, 3),
                "metadata": metadatas[i] if i < len(metadatas) else {}
            })

            print(f"  Doc {i+1} score: {similarity:.3f} | {doc[:60]}...")

        return retrieved

    def display_results(self, retrieved_docs: List[Dict]):
        if not retrieved_docs:
            print("No relevant documents found.")
            return
        for i, doc in enumerate(retrieved_docs, 1):
            print(f"\nDoc {i} | Score: {doc['score']}")
            print(doc["content"][:200] + "...")