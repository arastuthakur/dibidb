"""Embeddings storage with metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dibidb.similarity import normalize


@dataclass
class VectorRecord:
    id: str
    vector: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """In-memory store for normalized embedding vectors."""

    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self._ids: list[str] = []
        self._id_to_index: dict[str, int] = {}
        self._vectors: np.ndarray | None = None
        self._metadata: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def ids(self) -> list[str]:
        return list(self._ids)

    @property
    def vectors(self) -> np.ndarray:
        if self._vectors is None:
            return np.empty((0, self.dimension), dtype=np.float32)
        return self._vectors

    def get(self, vector_id: str) -> VectorRecord | None:
        if vector_id not in self._id_to_index:
            return None
        idx = self._id_to_index[vector_id]
        return VectorRecord(
            id=vector_id,
            vector=self.vectors[idx].copy(),
            metadata=dict(self._metadata.get(vector_id, {})),
        )

    def upsert(self, vector_id: str, vector: np.ndarray, metadata: dict[str, Any] | None = None) -> None:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.dimension:
            raise ValueError(f"expected dimension {self.dimension}, got {vector.shape[0]}")

        normalized = normalize(vector)
        if vector_id in self._id_to_index:
            self._vectors[self._id_to_index[vector_id]] = normalized
        else:
            idx = len(self._ids)
            self._ids.append(vector_id)
            self._id_to_index[vector_id] = idx
            row = normalized.reshape(1, -1)
            self._vectors = row if self._vectors is None else np.vstack([self._vectors, row])

        if metadata is not None:
            self._metadata[vector_id] = dict(metadata)
        elif vector_id not in self._metadata:
            self._metadata[vector_id] = {}

    def delete(self, vector_id: str) -> bool:
        if vector_id not in self._id_to_index:
            return False

        idx = self._id_to_index.pop(vector_id)
        self._metadata.pop(vector_id, None)
        last_id = self._ids[-1]

        if idx != len(self._ids) - 1:
            self._ids[idx] = last_id
            self._id_to_index[last_id] = idx
            self._vectors[idx] = self._vectors[-1]

        self._ids.pop()
        if self._vectors is not None:
            self._vectors = self._vectors[:-1]
            if not self._ids:
                self._vectors = None
        return True

    def index_of(self, vector_id: str) -> int | None:
        return self._id_to_index.get(vector_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "ids": self._ids,
            "vectors": self.vectors.tolist(),
            "metadata": self._metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VectorStore:
        store = cls(data["dimension"])
        vectors = np.asarray(data["vectors"], dtype=np.float32)
        for i, vector_id in enumerate(data["ids"]):
            store.upsert(vector_id, vectors[i], data.get("metadata", {}).get(vector_id, {}))
        return store
