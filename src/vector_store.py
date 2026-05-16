"""
FAISS Vector Store Module (Ultra Fast RAG Search)
"""

import faiss
import numpy as np
import uuid
from typing import List, Dict


class FAISSVectorStore:
    """High-performance FAISS-based vector database"""

    def __init__(self, embedding_dim: int = 384):
        """
        384 = all-MiniLM-L6-v2 embedding size
        """

        print("🚀 Initializing FAISS Vector Store...")

        self.embedding_dim = embedding_dim

        # 🔥 Index (cosine similarity via inner product)
        self.index = faiss.IndexFlatIP(embedding_dim)

        # Storage for metadata (FAISS does NOT store text)
        self.documents = []
        self.metadatas = []
        self.ids = []

        print("✓ FAISS Index ready")

    # -----------------------------
    # NORMALIZE (IMPORTANT for cosine similarity)
    # -----------------------------
    def _normalize(self, embeddings: np.ndarray):
        faiss.normalize_L2(embeddings)
        return embeddings

    # -----------------------------
    # ADD DOCUMENTS
    # -----------------------------
    def add_documents(self, documents: List[Dict], embeddings: np.ndarray):

        if len(documents) == 0:
            return

        if len(documents) != len(embeddings):
            raise ValueError("Mismatch between docs and embeddings")

        embeddings = embeddings.astype("float32")
        embeddings = self._normalize(embeddings)

        # 🔥 Add to FAISS index
        self.index.add(embeddings)

        # Store metadata separately
        for i, doc in enumerate(documents):
            self.documents.append(doc["content"])
            self.metadatas.append({
                "source": doc.get("source", "unknown"),
                "chunk_id": doc.get("chunk_id", i)
            })
            self.ids.append(str(uuid.uuid4()))

        print(f"✓ Added {len(documents)} documents to FAISS")

    # -----------------------------
    # SEARCH (ULTRA FAST)
    # -----------------------------
    def search(self, query_embedding: np.ndarray, n_results: int = 5):

        if self.index.ntotal == 0:
            return {"documents": [], "distances": [], "metadatas": []}

        query_embedding = query_embedding.astype("float32")
        query_embedding = self._normalize(np.array([query_embedding]))

        # 🔥 FAISS search (VERY FAST)
        distances, indices = self.index.search(query_embedding, n_results)

        docs = []
        metas = []
        dists = []

        for i in range(len(indices[0])):
            idx = indices[0][i]

            if idx == -1:
                continue

            docs.append(self.documents[idx])
            metas.append(self.metadatas[idx])
            dists.append(float(distances[0][i]))

        return {
            "documents": docs,
            "metadatas": metas,
            "distances": dists
        }

    # -----------------------------
    # STATS
    # -----------------------------
    def get_stats(self):
        return {
            "total_vectors": self.index.ntotal
        }


# Alias for backward compatibility
VectorStore = FAISSVectorStore