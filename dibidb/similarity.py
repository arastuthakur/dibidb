"""Cosine similarity utilities."""

from __future__ import annotations

import numpy as np


def normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize vectors along the last axis."""
    vectors = np.asarray(vectors, dtype=np.float32)
    # Compute the norm in float64 so squaring float32 values stays in range.
    norms = np.linalg.norm(vectors.astype(np.float64), axis=-1, keepdims=True)
    return (vectors / np.where(norms == 0, 1.0, norms)).astype(np.float32)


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


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return the k highest-score indices, preferring later indices for ties."""
    size = len(scores)
    if k <= 0:
        return np.empty(0, dtype=np.intp)
    if k >= size:
        return np.argsort(scores, kind="stable")[::-1]
    cutoff = np.partition(scores, size - k)[size - k]
    better = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[-(k - len(better)):]
    order = np.argsort(scores[better], kind="stable")[::-1]
    return np.concatenate((better[order], tied[::-1]))
