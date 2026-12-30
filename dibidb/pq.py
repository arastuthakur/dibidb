"""Product Quantization (PQ) for compressed vector search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dibidb.similarity import normalize


def _nearest_centroids(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    assignments = np.empty(len(vectors), dtype=np.intp)
    centroid_norms = np.einsum("ij,ij->i", centroids, centroids)
    # The vector norm is constant across centroids and cannot change the argmin.
    for start in range(0, len(vectors), 4096):
        batch = vectors[start:start + 4096]
        scores = batch @ centroids.T
        scores *= 2
        scores -= centroid_norms
        assignments[start:start + len(batch)] = np.argmax(scores, axis=1)
    return assignments


def _subspace_kmeans(subvectors: np.ndarray, k: int, max_iters: int = 15, seed: int = 42) -> np.ndarray:
    n = len(subvectors)
    if n == 0:
        raise ValueError("cannot train PQ on an empty vector set")
    k = min(k, n)
    rng = np.random.default_rng(seed)
    centroids = subvectors[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(max_iters):
        assignments = _nearest_centroids(subvectors, centroids)
        new_centroids = np.zeros_like(centroids)
        np.add.at(new_centroids, assignments, subvectors)
        counts = np.bincount(assignments, minlength=k)
        new_centroids /= np.maximum(counts[:, None], 1)
        empty = counts == 0
        new_centroids[empty] = subvectors[rng.integers(0, n, size=int(empty.sum()))]
        if np.allclose(new_centroids, centroids, atol=1e-5):
            break
        centroids = new_centroids
    return centroids.astype(np.float32)


@dataclass
class PQIndex:
    dimension: int
    m: int
    nbits: int = 8
    codebooks: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 0), dtype=np.float32))
    codes: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.uint8))
    trained: bool = False

    @property
    def sub_dim(self) -> int:
        if self.dimension % self.m != 0:
            raise ValueError(f"dimension {self.dimension} must be divisible by m={self.m}")
        return self.dimension // self.m

    @property
    def k(self) -> int:
        if not 1 <= self.nbits <= 8:
            raise ValueError("nbits must be between 1 and 8 because PQ codes are stored as uint8")
        return 1 << self.nbits

    @property
    def trained_k(self) -> int:
        return int(self.codebooks.shape[1]) if self.codebooks.ndim == 3 else 0

    def _split(self, vectors: np.ndarray) -> np.ndarray:
        return vectors.reshape(len(vectors), self.m, self.sub_dim)

    def train(self, vectors: np.ndarray) -> None:
        vectors = normalize(np.asarray(vectors, dtype=np.float32))
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(f"expected shape (n, {self.dimension})")
        if len(vectors) == 0:
            raise ValueError("cannot train PQ on an empty vector set")
        subvectors = self._split(vectors)
        codebook_size = min(self.k, len(vectors))
        self.codebooks = np.zeros((self.m, codebook_size, self.sub_dim), dtype=np.float32)
        for subspace in range(self.m):
            self.codebooks[subspace] = _subspace_kmeans(subvectors[:, subspace, :], codebook_size, seed=42 + subspace)
        self.trained = True

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        if not self.trained:
            raise RuntimeError("PQ index must be trained before encoding")
        vectors = normalize(np.asarray(vectors, dtype=np.float32))
        subvectors = self._split(vectors)
        codes = np.zeros((len(vectors), self.m), dtype=np.uint8)
        for subspace in range(self.m):
            codes[:, subspace] = _nearest_centroids(subvectors[:, subspace, :], self.codebooks[subspace])
        return codes

    def replace_at(self, idx: int, vector: np.ndarray) -> None:
        self.codes[idx] = self.encode(vector.reshape(1, -1))[0]

    def asymmetric_distance(self, query: np.ndarray) -> np.ndarray:
        if not self.trained or len(self.codes) == 0:
            return np.array([])
        query = normalize(np.asarray(query, dtype=np.float32).reshape(-1))
        query_sub = query.reshape(self.m, self.sub_dim)
        differences = self.codebooks - query_sub[:, None, :]
        distance_table = np.einsum("mki,mki->mk", differences, differences)
        distances = np.zeros(len(self.codes), dtype=np.float32)
        for subspace in range(self.m):
            distances += distance_table[subspace, self.codes[:, subspace]]
        return distances

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "m": self.m,
            "nbits": self.nbits,
            "codebook_size": self.trained_k,
            "trained": self.trained,
        }

    @classmethod
    def from_arrays(cls, codebooks: np.ndarray, codes: np.ndarray, nbits: int = 8) -> PQIndex:
        m, _, sub_dim = codebooks.shape
        index = cls(dimension=m * sub_dim, m=m, nbits=nbits)
        index.codebooks = codebooks.astype(np.float32)
        index.codes = codes.astype(np.uint8)
        index.trained = True
        return index
