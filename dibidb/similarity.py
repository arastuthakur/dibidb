"""Cosine similarity utilities."""

from __future__ import annotations

import numpy as np


def normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize vectors along the last axis."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        norm = np.linalg.norm(vectors)
        if norm == 0:
            return vectors
        return vectors / norm
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    return float(np.dot(normalize(a), normalize(b)))


def cosine_similarity_batch(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query and many vectors."""
    return normalize(vectors) @ normalize(query)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance, where lower is more similar."""
    return 1.0 - cosine_similarity(a, b)


def cosine_distance_batch(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Cosine distance between one query and many vectors."""
    return 1.0 - cosine_similarity_batch(query, vectors)
