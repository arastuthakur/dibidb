"""Hierarchical Navigable Small World (HNSW) index."""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dibidb.similarity import normalize


@dataclass
class HNSWNode:
    id: str
    vector: np.ndarray
    neighbors: dict[int, list[str]] = field(default_factory=dict)


class HNSWIndex:
    """Approximate nearest-neighbor search using HNSW graphs."""

    def __init__(
        self,
        dimension: int,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        ml: float = 1.0 / math.log(2),
        seed: int = 42,
    ):
        self.dimension = dimension
        self.m = m
        self.m_max0 = m * 2
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.ml = ml
        self.rng = random.Random(seed)
        self.nodes: dict[str, HNSWNode] = {}
        self.entry_point: str | None = None
        self.max_level = -1

    def _random_level(self) -> int:
        level = 0
        while self.rng.random() < (1.0 / self.m) and level < 16:
            level += 1
        return level

    def _max_neighbors(self, level: int) -> int:
        return self.m_max0 if level == 0 else self.m

    def _search_layer(self, query: np.ndarray, entry_ids: list[str], ef: int, level: int) -> list[tuple[float, str]]:
        visited: set[str] = set()
        candidates: list[tuple[float, str]] = []
        results: list[tuple[float, str]] = []

        for entry_id in entry_ids:
            if entry_id not in self.nodes:
                continue
            dist = 1.0 - float(np.dot(query, self.nodes[entry_id].vector))
            heapq.heappush(candidates, (dist, entry_id))
            heapq.heappush(results, (-dist, entry_id))
            visited.add(entry_id)

        while candidates:
            current_dist, current_id = heapq.heappop(candidates)
            worst_dist = -results[0][0] if results else float("inf")
            if current_dist > worst_dist:
                break

            for neighbor_id in self.nodes[current_id].neighbors.get(level, []):
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)
                dist = 1.0 - float(np.dot(query, self.nodes[neighbor_id].vector))
                worst_dist = -results[0][0] if results else float("inf")
                if len(results) < ef or dist < worst_dist:
                    heapq.heappush(candidates, (dist, neighbor_id))
                    heapq.heappush(results, (-dist, neighbor_id))
                    if len(results) > ef:
                        heapq.heappop(results)

        return sorted([(-dist, node_id) for dist, node_id in results], key=lambda x: x[0])

    def _select_neighbors(self, candidates: list[tuple[float, str]], m: int) -> list[str]:
        return [node_id for _, node_id in sorted(candidates, key=lambda x: x[0])[:m]]

    def add(self, vector_id: str, vector: np.ndarray) -> None:
        vector = normalize(np.asarray(vector, dtype=np.float32).reshape(-1))
        if vector.shape[0] != self.dimension:
            raise ValueError(f"expected dimension {self.dimension}, got {vector.shape[0]}")
        if vector_id in self.nodes:
            self.remove(vector_id)

        level = self._random_level()
        node = HNSWNode(id=vector_id, vector=vector)
        self.nodes[vector_id] = node

        if self.entry_point is None:
            self.entry_point = vector_id
            self.max_level = level
            return

        entry = self.entry_point
        for lc in range(self.max_level, level, -1):
            nearest = self._search_layer(vector, [entry], 1, lc)
            if nearest:
                entry = nearest[0][1]

        for lc in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(vector, [entry], self.ef_construction, lc)
            neighbors = self._select_neighbors(candidates, self._max_neighbors(lc))
            node.neighbors.setdefault(lc, [])
            for neighbor_id in neighbors:
                node.neighbors[lc].append(neighbor_id)
                neighbor = self.nodes[neighbor_id]
                neighbor.neighbors.setdefault(lc, [])
                if vector_id not in neighbor.neighbors[lc]:
                    neighbor.neighbors[lc].append(vector_id)
                max_n = self._max_neighbors(lc)
                if len(neighbor.neighbors[lc]) > max_n:
                    ranked = [
                        (1.0 - float(np.dot(neighbor.vector, self.nodes[n].vector)), n)
                        for n in neighbor.neighbors[lc]
                    ]
                    neighbor.neighbors[lc] = self._select_neighbors(ranked, max_n)
            if neighbors:
                entry = neighbors[0]

        if level > self.max_level:
            self.max_level = level
            self.entry_point = vector_id

    def remove(self, vector_id: str) -> None:
        if vector_id not in self.nodes:
            return
        for node in self.nodes.values():
            for level_neighbors in node.neighbors.values():
                if vector_id in level_neighbors:
                    level_neighbors.remove(vector_id)
        del self.nodes[vector_id]
        if self.entry_point == vector_id:
            self.entry_point = next(iter(self.nodes), None)
            self.max_level = max((max(node.neighbors.keys(), default=-1) for node in self.nodes.values()), default=-1)

    def search(self, query: np.ndarray, k: int, ef: int | None = None) -> list[tuple[str, float]]:
        if not self.nodes or self.entry_point is None:
            return []
        ef = max(ef or self.ef_search, k)
        query = normalize(np.asarray(query, dtype=np.float32).reshape(-1))
        entry = self.entry_point
        for lc in range(self.max_level, 0, -1):
            nearest = self._search_layer(query, [entry], 1, lc)
            if nearest:
                entry = nearest[0][1]
        candidates = self._search_layer(query, [entry], ef, 0)
        return [(node_id, 1.0 - dist) for dist, node_id in candidates[:k]]

    def build_from_store(self, ids: list[str], vectors: np.ndarray) -> None:
        order = list(range(len(ids)))
        self.rng.shuffle(order)
        for idx in order:
            self.add(ids[idx], vectors[idx])

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "ml": self.ml,
            "entry_point": self.entry_point,
            "max_level": self.max_level,
            "nodes": {
                node_id: {"vector": node.vector.tolist(), "neighbors": node.neighbors}
                for node_id, node in self.nodes.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HNSWIndex:
        index = cls(data["dimension"], data["m"], data["ef_construction"], data["ef_search"], data.get("ml", 1.0 / math.log(2)))
        index.entry_point = data.get("entry_point")
        index.max_level = data.get("max_level", -1)
        for node_id, node_data in data["nodes"].items():
            index.nodes[node_id] = HNSWNode(
                id=node_id,
                vector=np.asarray(node_data["vector"], dtype=np.float32),
                neighbors={int(k): v for k, v in node_data["neighbors"].items()},
            )
        return index
