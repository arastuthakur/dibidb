"""Test suite for vector database."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from dibidb.database import IndexConfig, IndexType, VectorDatabase
from dibidb.similarity import cosine_similarity
from dibidb.storage import VectorStore


def _random_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, dim)).astype(np.float32)


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        assert cosine_similarity(a, b) == pytest.approx(0.0)


class TestVectorStore:
    def test_upsert_and_get(self):
        store = VectorStore(3)
        store.upsert("a", [1, 0, 0], {"label": "x"})
        record = store.get("a")
        assert record is not None
        assert record.id == "a"
        assert record.metadata["label"] == "x"

    def test_delete(self):
        store = VectorStore(3)
        store.upsert("a", [1, 0, 0])
        store.upsert("b", [0, 1, 0])
        assert store.delete("a")
        assert store.get("a") is None
        assert len(store) == 1


class TestFlatSearch:
    def test_returns_nearest(self):
        db = VectorDatabase("test", 4, IndexConfig(index_type=IndexType.FLAT))
        db.insert("a", [1, 0, 0, 0])
        db.insert("b", [0.9, 0.1, 0, 0])
        db.insert("c", [0, 1, 0, 0])
        results = db.search([1, 0, 0, 0], k=2)
        assert len(results) == 2
        assert results[0].id == "a"
        assert results[0].score > results[1].score


class TestHNSW:
    def test_finds_neighbors(self):
        dim = 8
        config = IndexConfig(index_type=IndexType.HNSW, hnsw_ef_search=50)
        db = VectorDatabase("hnsw", dim, config)
        vectors = _random_vectors(50, dim)
        for i in range(50):
            db.insert(f"v{i}", vectors[i])
        query = vectors[0]
        results = db.search(query, k=5)
        assert len(results) == 5
        assert results[0].id == "v0"


class TestIVF:
    def test_finds_neighbors(self):
        dim = 8
        config = IndexConfig(index_type=IndexType.IVF, ivf_nlist=4, ivf_nprobe=4)
        db = VectorDatabase("ivf", dim, config)
        vectors = _random_vectors(40, dim)
        db.insert_batch([{"id": f"v{i}", "vector": vectors[i].tolist()} for i in range(40)])
        results = db.search(vectors[0], k=5)
        assert len(results) == 5
        assert any(r.id == "v0" for r in results)


class TestIVFPQ:
    def test_finds_neighbors(self):
        dim = 16
        config = IndexConfig(index_type=IndexType.IVF_PQ, ivf_nlist=4, pq_m=8)
        db = VectorDatabase("ivfpq", dim, config)
        vectors = _random_vectors(60, dim)
        db.insert_batch([{"id": f"v{i}", "vector": vectors[i].tolist()} for i in range(60)])
        results = db.search(vectors[5], k=5)
        assert len(results) == 5
        assert db.pq is not None
        assert db.pq.trained
        assert db.pq.trained_k == 60


class TestFilters:
    def test_metadata_filtering(self):
        db = VectorDatabase("filters", 4, IndexConfig(index_type=IndexType.HNSW))
        db.insert("public", [1, 0, 0, 0], {"tenant": "a", "public": True})
        db.insert("private", [0.99, 0.01, 0, 0], {"tenant": "b", "public": False})

        results = db.search(
            [1, 0, 0, 0],
            k=2,
            filter={"tenant": "b", "public": {"$eq": False}},
        )
        assert [r.id for r in results] == ["private"]


class TestReindex:
    def test_reindex_changes_index_without_losing_data(self):
        db = VectorDatabase("reindex", 8, IndexConfig(index_type=IndexType.FLAT))
        vectors = _random_vectors(20, 8)
        db.insert_batch([{"id": f"v{i}", "vector": vectors[i].tolist()} for i in range(20)])

        stats = db.reindex(IndexConfig(index_type=IndexType.IVF, ivf_nlist=4, ivf_nprobe=4))

        assert stats["from_index"] == "flat"
        assert stats["to_index"] == "ivf"
        assert len(db.store) == 20
        assert db.search(vectors[0], k=3)


class TestPersistence:
    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = IndexConfig(index_type=IndexType.HNSW)
            db = VectorDatabase("persist", 4, config, persistence_path=tmp)
            db.insert("x", [1, 0, 0, 0], {"tag": "one"})
            db.insert("y", [0, 1, 0, 0])
            db.save()

            loaded = VectorDatabase.load("persist", tmp)
            assert len(loaded.store) == 2
            assert loaded.get("x").metadata["tag"] == "one"
            results = loaded.search([1, 0, 0, 0], k=1)
            assert results[0].id == "x"
