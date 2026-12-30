"""Test suite for vector database."""

import json
import tempfile

import numpy as np
import pytest

from dibidb.database import IndexConfig, IndexType, VectorDatabase
from dibidb.persistence import PersistenceManager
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

    def test_growth_batch_update_and_swap_delete(self):
        db = VectorDatabase("buffer", 2)
        for index in range(40):
            db.insert(str(index), [1, 0])
        db.delete("0")
        assert db.store.id_at(0) == "39"
        db.insert_batch([
            {"id": "new", "vector": [1, 0]},
            {"id": "39", "vector": [0, 1]},
            {"id": "new", "vector": [0, -1]},
        ])
        assert db.store.vectors.shape == (40, 2)
        assert db.get("0") is None
        assert db.search([0, 1], k=1)[0].id == "39"
        assert db.search([0, -1], k=1)[0].id == "new"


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

    def test_top_k_deterministically_breaks_ties(self):
        db = VectorDatabase("ties", 2)
        for index in range(25):
            db.insert(str(index), [1, 0], {"group": "one"})
        assert [r.id for r in db.search([1, 0], k=3)] == ["24", "23", "22"]
        filtered = db.search([1, 0], k=3, filter={"group": "one"}, filter_strategy="pre")
        assert [r.id for r in filtered] == ["24", "23", "22"]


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

    @pytest.mark.parametrize("index_type", list(IndexType))
    def test_empty_and_trained_snapshots(self, tmp_path, index_type):
        config = IndexConfig(index_type=index_type, pq_m=2, pq_nbits=2)
        db = VectorDatabase("snapshot", 4, config, tmp_path)
        db.save()
        assert VectorDatabase.load("snapshot", tmp_path).stats() == db.stats()
        vectors = _random_vectors(12, 4)
        db.insert_batch([{"id": str(i), "vector": vector, "metadata": {"nested": {"i": i}}}
                         for i, vector in enumerate(vectors)])
        db.save()
        loaded = VectorDatabase.load("snapshot", tmp_path)
        assert loaded.stats() == db.stats()
        assert loaded.search(vectors[0], k=2) == db.search(vectors[0], k=2)

    def test_loads_legacy_collection(self, tmp_path):
        folder = tmp_path / "legacy"
        folder.mkdir()
        (folder / "manifest.json").write_text(
            json.dumps({"name": "legacy", "dimension": 2, "ids": ["a"]}), encoding="utf-8",
        )
        np.save(folder / "vectors.npy", np.array([[1, 0]], dtype=np.float32))
        db = VectorDatabase.load("legacy", tmp_path)
        assert db.search([1, 0], k=1)[0].id == "a"
        db.save()
        assert (folder / "snapshot.npz").is_file()

    def test_failed_snapshot_keeps_previous_data(self, tmp_path, monkeypatch):
        db = VectorDatabase("auto", 2, IndexConfig(auto_persist=True), tmp_path)
        db.insert("a", [1, 0])

        def fail_write(*args, **kwargs):
            raise OSError("simulated write failure")

        monkeypatch.setattr(np, "savez", fail_write)
        with pytest.raises(OSError):
            db.insert("b", [0, 1])
        assert db.store.ids == VectorDatabase.load("auto", tmp_path).store.ids == ["a"]
        assert not list((tmp_path / "auto").glob(".snapshot-*"))

    @pytest.mark.parametrize("name", ["", ".", "name/child", "NUL", "name.", "x:y"])
    def test_rejects_invalid_collection_names(self, tmp_path, name):
        with pytest.raises(ValueError, match="invalid collection name"):
            PersistenceManager(tmp_path).collection_path(name)


def test_invalid_batch_or_update_does_not_change_hnsw():
    db = VectorDatabase("updates", 2, IndexConfig(index_type=IndexType.HNSW))
    db.insert("a", [1, 0])
    with pytest.raises(ValueError):
        db.insert("a", [np.inf, 0])
    with pytest.raises(ValueError):
        db.insert_batch([{"id": "b", "vector": [0, 1]}, {"id": "c", "vector": [1]}])
    assert db.store.ids == ["a"]
    assert db.search([1, 0], k=1)[0].id == "a"
    db.insert_batch([{"id": "b", "vector": [0, 1]}], retrain=False)
    assert db.search([0, 1], k=1)[0].id == "b"


def test_filter_composes_clauses_and_handles_mixed_values():
    db = VectorDatabase("mixed", 2)
    db.insert("a", [1, 0], {"number": 5, "present": None})
    db.insert("b", [0, 1], {"number": "five"})
    query_filter = {"$and": [{"number": {"$gte": 5}}], "present": {"$exists": True}}
    assert [r.id for r in db.search([1, 0], filter=query_filter)] == ["a"]
    with pytest.raises(ValueError):
        VectorDatabase("empty", 2).search([1, 0], filter={"number": {"$in": 5}})
