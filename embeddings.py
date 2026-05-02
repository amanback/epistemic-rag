"""
embeddings.py — Local sentence-transformers embeddings
Uses all-MiniLM-L6-v2 (384-dim, ~90MB, runs on CPU, completely free)
"""

from __future__ import annotations

import numpy as np

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model = None  # lazy-loaded only at step 4 (embedding), not at import time


def load_model():
    """Lazy-load SentenceTransformer only when first needed (step 4).
    Avoids loading PyTorch (~1.5GB RAM) before PDF ingestion completes.
    """
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # deferred import
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def embed(text: str) -> np.ndarray:
    """Embed a single string → (384,) float32 array."""
    model = load_model()
    vec = model.encode(text, normalize_embeddings=True, show_progress_bar=False)
    return vec.astype(np.float32)


def embed_batch(texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
    """
    Embed a list of strings → (N, 384) float32 matrix.
    Uses batch encoding for efficiency.
    """
    model = load_model()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    )
    return vecs.astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two vectors.
    Since all-MiniLM-L6-v2 normalizes output, this is just a dot product.
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def model_info() -> dict:
    """Return info about the loaded model."""
    return {
        "model_name": _MODEL_NAME,
        "embedding_dim": 384,
        "loaded": _model is not None,
    }
