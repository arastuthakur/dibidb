"""Inverted File (IVF) index."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dibidb.similarity import normalize, top_indices


def _assign_clusters(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    assignments = np.empty(len(vectors), dtype=np.intp)
    # Bound the temporary score matrix even for large collections.
    for start in range(0, len(vectors), 4096):
        batch = vectors[start:start + 4096]
        assignments[start:start + len(batch)] = np.argmax(batch @ centroids.T, axis=1)
    return assignments


def _kmeans(vectors: np.ndarray, k: int, max_iters: int = 20, seed: int = 42) -> np.ndarray:
    n = len(vectors)
    if n == 0:
        raise ValueError("cannot cluster empty vector set")
    k = min(k, n)
    rng = np.random.default_rng(seed)
    centroids = vectors[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(max_iters):
        assignments = _assign_clusters(vectors, centroids)
        new_centroids = np.zeros_like(centroids)
        np.add.at(new_centroids, assignments, vectors)
        counts = np.bincount(assignments, minlength=k)
        for j in range(k):
            if counts[j] == 0:
                new_centroids[j] = vectors[rng.integers(0, n)]
        new_centroids = normalize(new_centroids)
        if np.allclose(new_centroids, centroids, atol=1e-5):
            break
        centroids = new_centroids
    return centroids.astype(np.float32)


@dataclass
class IVFIndex:
    dimension: int
    nlist: int
    nprobe: int = 4
    centroids: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float32))
    inverted_lists: dict[int, list[int]] = field(default_factory=dict)
    trained: bool = False

    def train(self, vectors: np.ndarray) -> None:
        vectors = normalize(np.asarray(vectors, dtype=np.float32))
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(f"expected ({len(vectors)}, {self.dimension}) vectors")
        self.centroids = _kmeans(vectors, self.nlist)
        self.inverted_lists = {i: [] for i in range(len(self.centroids))}
        self.trained = True

    def assign(self, vector: np.ndarray) -> int:
        vector = normalize(np.asarray(vector, dtype=np.float32).reshape(-1))
        return int(np.argmin(1.0 - (self.centroids @ vector)))

    def add_vector(self, store_index: int, vector: np.ndarray) -> None:
        if not self.trained:
            raise RuntimeError("IVF index must be trained before adding vectors")
        self.inverted_lists.setdefault(self.assign(vector), []).append(store_index)

    def remove_index(self, store_index: int) -> None:
        for cluster_list in self.inverted_lists.values():
            if store_index in cluster_list:
                cluster_list.remove(store_index)

    def rebuild_lists(self, vectors: np.ndarray) -> None:
        if not self.trained:
            self.train(vectors)
        self.inverted_lists = {i: [] for i in range(len(self.centroids))}
        for idx, cluster in enumerate(_assign_clusters(vectors, self.centroids)):
            self.inverted_lists[int(cluster)].append(idx)

    def search(
        self, query: np.ndarray, vectors: np.ndarray, k: int, *, vectors_normalized: bool = False
    ) -> list[tuple[int, float]]:
        if not self.trained or len(vectors) == 0:
            return []
        query = normalize(np.asarray(query, dtype=np.float32).reshape(-1))
        probe_count = min(self.nprobe, len(self.centroids))
        probe_clusters = np.argsort(1.0 - (self.centroids @ query))[:probe_count]
        candidate_indices: list[int] = []
        for cluster in probe_clusters:
            candidate_indices.extend(self.inverted_lists.get(int(cluster), []))
        if not candidate_indices:
            return []
        candidates = vectors[candidate_indices]
        if not vectors_normalized:
            candidates = normalize(candidates)
        similarities = candidates @ query
        return [(candidate_indices[i], float(similarities[i])) for i in top_indices(similarities, k)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "centroids": self.centroids.tolist(),
            "trained": self.trained,
            "inverted_lists": {str(k): v for k, v in self.inverted_lists.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IVFIndex:
        index = cls(data["dimension"], data["nlist"], data.get("nprobe", 4))
        index.trained = data.get("trained", False)
        index.centroids = np.asarray(data["centroids"], dtype=np.float32)
        index.inverted_lists = {int(k): v for k, v in data.get("inverted_lists", {}).items()}
        return index
