"""Embeddings storage with metadata."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dibidb.similarity import normalize
from dibidb.validation import vector_array


@dataclass
class VectorRecord:
    id: str
    vector: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """In-memory store for normalized embedding vectors."""

    def __init__(self, dimension: int):
        if type(dimension) is not int or dimension <= 0:
            raise ValueError("dimension must be a positive integer")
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
        return self._vectors[:len(self._ids)]

    def get(self, vector_id: str) -> VectorRecord | None:
        if vector_id not in self._id_to_index:
            return None
        idx = self._id_to_index[vector_id]
        return VectorRecord(
            id=vector_id,
            vector=self.vectors[idx].copy(),
            metadata=self.metadata_for(vector_id),
        )

    def upsert(self, vector_id: str, vector: np.ndarray, metadata: dict[str, Any] | None = None) -> None:
        normalized, copied_metadata = self.prepare(vector_id, vector, metadata)
        self.upsert_prepared(vector_id, normalized, copied_metadata)

    def prepare(
        self, vector_id: str, vector: np.ndarray, metadata: dict[str, Any] | None
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        if not isinstance(vector_id, str) or not vector_id:
            raise ValueError("vector ID must be a nonempty string")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        return normalize(vector_array(vector, self.dimension)), deepcopy(metadata)

    def upsert_prepared(self, vector_id: str, normalized: np.ndarray, metadata: dict[str, Any] | None) -> None:
        if vector_id in self._id_to_index:
            self._vectors[self._id_to_index[vector_id]] = normalized
        else:
            idx = len(self._ids)
            self._reserve(idx + 1)
            self._vectors[idx] = normalized
            self._ids.append(vector_id)
            self._id_to_index[vector_id] = idx

        if metadata is not None:
            self._metadata[vector_id] = metadata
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
            self._vectors[idx] = self._vectors[len(self._ids) - 1]

        self._ids.pop()
        if not self._ids:
            self._vectors = None
        elif len(self._ids) <= len(self._vectors) // 4:
            self._vectors = self.vectors.copy()
        return True

    def index_of(self, vector_id: str) -> int | None:
        return self._id_to_index.get(vector_id)

    def id_at(self, index: int) -> str:
        return self._ids[index]

    def metadata_for(self, vector_id: str) -> dict[str, Any]:
        return deepcopy(self._metadata.get(vector_id, {}))

    def matching_ids(self, filt: dict[str, Any]) -> list[str]:
        from dibidb.filters import matches_filter

        return [vector_id for vector_id in self._ids if matches_filter(self._metadata[vector_id], filt)]

    def metadata_snapshot(self) -> dict[str, dict[str, Any]]:
        return deepcopy(self._metadata)

    def load_rows(self, ids: list[str], vectors: np.ndarray, metadata: dict[str, dict[str, Any]]) -> None:
        self._ids = list(ids)
        self._id_to_index = {vector_id: index for index, vector_id in enumerate(ids)}
        self._vectors = vectors.copy() if len(vectors) else None
        self._metadata = {vector_id: deepcopy(metadata.get(vector_id, {})) for vector_id in ids}

    def upsert_prepared_batch(self, items: list[tuple[str, np.ndarray, dict[str, Any] | None]]) -> None:
        new_ids = {vector_id for vector_id, _, _ in items if vector_id not in self._id_to_index}
        self._reserve(len(self._ids) + len(new_ids))
        for vector_id, vector, metadata in items:
            self.upsert_prepared(vector_id, vector, metadata)

    def _reserve(self, capacity: int) -> None:
        current = len(self._vectors) if self._vectors is not None else 0
        if capacity > current:
            buffer = np.empty((max(capacity, 16, current * 2), self.dimension), dtype=np.float32)
            buffer[:len(self._ids)] = self.vectors
            self._vectors = buffer

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "ids": self.ids,
            "vectors": self.vectors.tolist(),
            "metadata": self.metadata_snapshot(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VectorStore:
        store = cls(data["dimension"])
        vectors = np.asarray(data["vectors"], dtype=np.float32)
        for i, vector_id in enumerate(data["ids"]):
            store.upsert(vector_id, vectors[i], data.get("metadata", {}).get(vector_id, {}))
        return store
