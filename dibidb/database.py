"""Main DiBiDB database orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

import numpy as np

from dibidb.filters import estimate_selectivity, filter_ids
from dibidb.hnsw import HNSWIndex
from dibidb.ivf import IVFIndex
from dibidb.persistence import PersistenceManager
from dibidb.pq import PQIndex
from dibidb.similarity import cosine_similarity_batch
from dibidb.storage import VectorStore


class IndexType(str, Enum):
    FLAT = "flat"
    HNSW = "hnsw"
    IVF = "ivf"
    IVF_PQ = "ivf_pq"


FilterStrategy = Literal["auto", "pre", "post"]


@dataclass
class SearchResult:
    id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class IndexConfig:
    index_type: IndexType = IndexType.FLAT
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 50
    ivf_nlist: int = 8
    ivf_nprobe: int = 4
    pq_m: int = 8
    pq_nbits: int = 8
    auto_persist: bool = False
    filter_selectivity_threshold: float = 0.3


class VectorDatabase:
    """Vector database with flat, HNSW, IVF, and IVF_PQ search."""

    def __init__(self, name: str, dimension: int, config: IndexConfig | None = None, persistence_path: str | None = None):
        self.name = name
        self.config = config or IndexConfig()
        self.store = VectorStore(dimension)
        self.hnsw: HNSWIndex | None = None
        self.ivf: IVFIndex | None = None
        self.pq: PQIndex | None = None
        self._persistence = PersistenceManager(persistence_path) if persistence_path else None
        self._init_indexes()

    def _init_indexes(self) -> None:
        dim = self.store.dimension
        if self.config.index_type == IndexType.HNSW:
            self.hnsw = HNSWIndex(dim, self.config.hnsw_m, self.config.hnsw_ef_construction, self.config.hnsw_ef_search)
        if self.config.index_type in (IndexType.IVF, IndexType.IVF_PQ):
            self.ivf = IVFIndex(dim, self.config.ivf_nlist, self.config.ivf_nprobe)
        if self.config.index_type == IndexType.IVF_PQ:
            if dim % self.config.pq_m != 0:
                raise ValueError(f"dimension {dim} must be divisible by pq_m={self.config.pq_m}")
            self.pq = PQIndex(dim, self.config.pq_m, self.config.pq_nbits)

    def _metadata_map(self) -> dict[str, dict[str, Any]]:
        return {vid: dict(self.store.get(vid).metadata) for vid in self.store.ids}

    def _maybe_persist(self) -> None:
        if self.config.auto_persist and self._persistence is not None:
            self.save()

    def _retrain_indexes(self) -> None:
        vectors = self.store.vectors
        if len(vectors) == 0:
            return
        if self.ivf is not None:
            self.ivf.train(vectors)
            self.ivf.rebuild_lists(vectors)
        if self.pq is not None:
            self.pq.train(vectors)
            self.pq.codes = self.pq.encode(vectors)
        if self.hnsw is not None and self.config.index_type == IndexType.HNSW:
            self.hnsw = HNSWIndex(
                self.store.dimension,
                self.config.hnsw_m,
                self.config.hnsw_ef_construction,
                self.config.hnsw_ef_search,
            )
            self.hnsw.build_from_store(self.store.ids, vectors)

    def _ensure_ivf_trained(self) -> None:
        if self.ivf is None or self.ivf.trained:
            return
        if len(self.store) >= self.config.ivf_nlist:
            self.ivf.train(self.store.vectors)
            self.ivf.rebuild_lists(self.store.vectors)

    def _ensure_pq_trained(self) -> None:
        if self.pq is None or self.pq.trained:
            return
        if len(self.store) >= self.config.pq_m * 4:
            self.pq.train(self.store.vectors)
            self.pq.codes = self.pq.encode(self.store.vectors)

    def insert(self, vector_id: str, vector: list[float] | np.ndarray, metadata: dict[str, Any] | None = None) -> None:
        is_new = self.store.index_of(vector_id) is None
        if not is_new and self.hnsw is not None:
            self.hnsw.remove(vector_id)
        self.store.upsert(vector_id, np.asarray(vector, dtype=np.float32), metadata)
        idx = self.store.index_of(vector_id)
        assert idx is not None
        vec = self.store.vectors[idx]

        if self.hnsw is not None:
            self.hnsw.add(vector_id, vec)
        if self.ivf is not None:
            was_trained = self.ivf.trained
            self._ensure_ivf_trained()
            if self.ivf.trained and was_trained:
                if not is_new:
                    self.ivf.remove_index(idx)
                self.ivf.add_vector(idx, vec)
        if self.pq is not None:
            was_trained = self.pq.trained
            self._ensure_pq_trained()
            if self.pq.trained and was_trained:
                if is_new:
                    new_code = self.pq.encode(vec.reshape(1, -1))
                    self.pq.codes = np.vstack([self.pq.codes, new_code]) if len(self.pq.codes) else new_code
                else:
                    self.pq.replace_at(idx, vec)
        self._maybe_persist()

    def insert_batch(self, items: list[dict[str, Any]], retrain: bool = True) -> int:
        if self.config.index_type in (IndexType.IVF, IndexType.IVF_PQ) and not retrain:
            raise ValueError("retrain=False is not supported for IVF or IVF_PQ indexes")
        for item in items:
            self.store.upsert(item["id"], np.asarray(item["vector"], dtype=np.float32), item.get("metadata", {}))
        if retrain and self.config.index_type != IndexType.FLAT:
            self._retrain_indexes()
        self._maybe_persist()
        return len(items)

    def delete(self, vector_id: str) -> bool:
        if self.store.index_of(vector_id) is None:
            return False
        if self.hnsw is not None:
            self.hnsw.remove(vector_id)
        deleted = self.store.delete(vector_id)
        if deleted and self.config.index_type in (IndexType.IVF, IndexType.IVF_PQ) and len(self.store) > 0:
            self._retrain_indexes()
        elif deleted and len(self.store) == 0:
            self.hnsw = None
            self.ivf = None
            self.pq = None
            self._init_indexes()
        if deleted:
            self._maybe_persist()
        return deleted

    def get(self, vector_id: str) -> SearchResult | None:
        record = self.store.get(vector_id)
        if record is None:
            return None
        return SearchResult(record.id, 1.0, record.metadata)

    def list_vectors(self, offset: int = 0, limit: int = 100) -> list[SearchResult]:
        limit = max(1, min(limit, 1000))
        offset = max(0, offset)
        return [
            SearchResult(vid, 1.0, dict(self.store.get(vid).metadata))
            for vid in self.store.ids[offset : offset + limit]
        ]

    def search(
        self,
        query: list[float] | np.ndarray,
        k: int = 10,
        ef: int | None = None,
        filter: dict[str, Any] | None = None,
        filter_strategy: FilterStrategy = "auto",
    ) -> list[SearchResult]:
        query = np.asarray(query, dtype=np.float32)
        if len(self.store) == 0:
            return []
        metadata_map = self._metadata_map()
        allowed_ids = filter_ids(self.store.ids, metadata_map, filter)
        if filter and not allowed_ids:
            return []
        if filter:
            selectivity = estimate_selectivity(self.store.ids, metadata_map, filter)
            use_pre = filter_strategy == "pre" or (
                filter_strategy == "auto" and selectivity <= self.config.filter_selectivity_threshold
            )
            if use_pre:
                return self._search_pre_filtered(query, k, allowed_ids)
            return self._search_post_filtered(query, k, allowed_ids, ef=ef)
        return self._search_unfiltered(query, min(k, len(self.store)), ef=ef)

    def _search_pre_filtered(self, query: np.ndarray, k: int, allowed_ids: list[str]) -> list[SearchResult]:
        indices = [self.store.index_of(vid) for vid in allowed_ids]
        indices = [i for i in indices if i is not None]
        if not indices:
            return []
        similarities = cosine_similarity_batch(query, self.store.vectors[indices])
        top_local = np.argsort(similarities)[::-1][: min(k, len(indices))]
        return [
            SearchResult(allowed_ids[local_i], float(similarities[local_i]), dict(self.store.get(allowed_ids[local_i]).metadata))
            for local_i in top_local
        ]

    def _search_post_filtered(self, query: np.ndarray, k: int, allowed_ids: list[str], ef: int | None = None) -> list[SearchResult]:
        allowed_set = set(allowed_ids)
        candidates = self._search_unfiltered(query, min(max(k * 20, 100), len(self.store)), ef=ef)
        filtered = [r for r in candidates if r.id in allowed_set]
        if len(filtered) >= k:
            return filtered[:k]
        seen = {r.id for r in filtered}
        top_up = [r for r in self._search_pre_filtered(query, k, allowed_ids) if r.id not in seen]
        return (filtered + top_up)[:k]

    def _search_unfiltered(self, query: np.ndarray, k: int, ef: int | None = None) -> list[SearchResult]:
        if self.config.index_type == IndexType.FLAT:
            return self._search_flat(query, k)
        if self.config.index_type == IndexType.HNSW and self.hnsw is not None:
            return self._results_from_ids(self.hnsw.search(query, k, ef=ef))
        if self.config.index_type == IndexType.IVF and self.ivf is not None:
            if not self.ivf.trained:
                return self._search_flat(query, k)
            return [self._result_from_index(idx, score) for idx, score in self.ivf.search(query, self.store.vectors, k)]
        if self.config.index_type == IndexType.IVF_PQ:
            return self._search_ivf_pq(query, k, ef=ef)
        return self._search_flat(query, k)

    def _result_from_index(self, idx: int, score: float) -> SearchResult:
        vid = self.store.ids[idx]
        return SearchResult(vid, float(score), dict(self.store.get(vid).metadata))

    def _results_from_ids(self, results: list[tuple[str, float]]) -> list[SearchResult]:
        out: list[SearchResult] = []
        for node_id, score in results:
            record = self.store.get(node_id)
            out.append(SearchResult(node_id, float(score), dict(record.metadata) if record else {}))
        return out

    def _search_flat(self, query: np.ndarray, k: int) -> list[SearchResult]:
        similarities = cosine_similarity_batch(query, self.store.vectors)
        return [self._result_from_index(int(i), float(similarities[i])) for i in np.argsort(similarities)[::-1][:k]]

    def _search_ivf_pq(self, query: np.ndarray, k: int, ef: int | None = None) -> list[SearchResult]:
        if self.ivf is not None and self.ivf.trained:
            candidate_k = min(max(k * 10, ef or self.config.hnsw_ef_search), len(self.store))
            ivf_ranked = self.ivf.search(query, self.store.vectors, candidate_k)
            if self.pq is not None and self.pq.trained:
                pq_distances = self.pq.asymmetric_distance(query)
                max_dist = float(pq_distances.max()) if len(pq_distances) else 1.0
                scored = sorted(
                    (
                        (idx, float(1.0 - pq_distances[idx] / (max_dist + 1e-8)))
                        for idx, _ in ivf_ranked
                        if idx < len(pq_distances)
                    ),
                    key=lambda x: x[1],
                    reverse=True,
                )[:k]
                return [self._result_from_index(idx, score) for idx, score in scored]
            return [self._result_from_index(idx, score) for idx, score in ivf_ranked[:k]]
        return self._search_flat(query, k)

    def reindex(self, new_config: IndexConfig | None = None) -> dict[str, Any]:
        old_type = self.config.index_type
        if new_config is not None:
            self.config = new_config
        self.hnsw = None
        self.ivf = None
        self.pq = None
        self._init_indexes()
        if len(self.store) > 0 and self.config.index_type != IndexType.FLAT:
            self._retrain_indexes()
        self._maybe_persist()
        return {"name": self.name, "from_index": old_type.value, "to_index": self.config.index_type.value, "count": len(self.store)}

    def save(self) -> str:
        if self._persistence is None:
            raise RuntimeError("persistence path not configured")
        return str(self._persistence.save_collection(self.name, self.to_state()))

    @classmethod
    def load(cls, name: str, persistence_path: str) -> VectorDatabase:
        manager = PersistenceManager(persistence_path)
        state = manager.load_collection(name)
        raw_config = state.get("index_config", {})
        config = IndexConfig(
            index_type=IndexType(state.get("index_type", "flat")),
            hnsw_m=raw_config.get("hnsw_m", 16),
            hnsw_ef_construction=raw_config.get("hnsw_ef_construction", 200),
            hnsw_ef_search=raw_config.get("hnsw_ef_search", 50),
            ivf_nlist=raw_config.get("ivf_nlist", 8),
            ivf_nprobe=raw_config.get("ivf_nprobe", 4),
            pq_m=raw_config.get("pq_m", 8),
            pq_nbits=raw_config.get("pq_nbits", 8),
            auto_persist=raw_config.get("auto_persist", False),
            filter_selectivity_threshold=raw_config.get("filter_selectivity_threshold", 0.3),
        )
        db = cls(name, state["store"].dimension, config, persistence_path)
        db.store = state["store"]
        db.hnsw = state.get("hnsw")
        db.ivf = state.get("ivf")
        db.pq = state.get("pq")
        return db

    def to_state(self) -> dict[str, Any]:
        return {
            "store": self.store,
            "index_type": self.config.index_type.value,
            "index_config": {
                "hnsw_m": self.config.hnsw_m,
                "hnsw_ef_construction": self.config.hnsw_ef_construction,
                "hnsw_ef_search": self.config.hnsw_ef_search,
                "ivf_nlist": self.config.ivf_nlist,
                "ivf_nprobe": self.config.ivf_nprobe,
                "pq_m": self.config.pq_m,
                "pq_nbits": self.config.pq_nbits,
                "auto_persist": self.config.auto_persist,
                "filter_selectivity_threshold": self.config.filter_selectivity_threshold,
            },
            "hnsw": self.hnsw,
            "ivf": self.ivf,
            "pq": self.pq,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dimension": self.store.dimension,
            "count": len(self.store),
            "index_type": self.config.index_type.value,
            "auto_persist": self.config.auto_persist,
            "hnsw_nodes": len(self.hnsw.nodes) if self.hnsw else 0,
            "ivf_trained": self.ivf.trained if self.ivf else False,
            "ivf_lists": len(self.ivf.inverted_lists) if self.ivf else 0,
            "pq_trained": self.pq.trained if self.pq else False,
            "pq_codebook_size": self.pq.trained_k if self.pq else None,
            "pq_compression_ratio": round((self.store.dimension * 4) / self.config.pq_m, 2) if self.pq else None,
        }
