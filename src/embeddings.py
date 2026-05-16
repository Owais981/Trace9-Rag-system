"""
EmbeddingsGenerator — Optimized with LRU query cache
"""

from sentence_transformers import SentenceTransformer
from functools import lru_cache
from typing import List
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingsGenerator:
    """Fast embedding generator with singleton model + query cache"""

    _model = None

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):

        if EmbeddingsGenerator._model is None:
            logger.info(f"Loading embedding model: {model_name}")
            EmbeddingsGenerator._model = SentenceTransformer(
                model_name,
                device="cpu"
            )
            logger.info("✓ Embedding model loaded")

        self.model = EmbeddingsGenerator._model

        # LRU cache bound to this instance
        self._cached_embed = lru_cache(maxsize=256)(self._embed_text)

    # ---------------------------
    # INTERNAL (CACHED)
    # ---------------------------
    def _embed_text(self, text: str) -> tuple:
        """Returns embedding as a tuple (hashable for lru_cache)"""
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return tuple(embedding.tolist())

    # ---------------------------
    # SINGLE EMBEDDING (FAST + CACHED)
    # ---------------------------
    def generate_single_embedding(self, text: str) -> np.ndarray:
        """Cached single embedding — near-zero cost on repeated queries"""

        if not text or not isinstance(text, str):
            return np.array([])

        text = text.strip()
        if not text:
            return np.array([])

        try:
            cached = self._cached_embed(text)
            return np.array(cached, dtype="float32")
        except Exception as e:
            logger.error(f"Single embedding error: {e}")
            return np.array([])

    # ---------------------------
    # BATCH EMBEDDINGS
    # ---------------------------
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Batch embedding for ingestion (not query time)"""

        if not texts:
            return np.array([])

        texts = [str(t).strip() for t in texts if t and str(t).strip()]
        if not texts:
            return np.array([])

        try:
            logger.info(f"Generating embeddings for {len(texts)} texts")
            embeddings = self.model.encode(
                texts,
                batch_size=32,          # increased from 8 — fine for ingestion
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            return np.array(embeddings)
        except Exception as e:
            logger.error(f"Batch embedding error: {e}")
            return np.array([])