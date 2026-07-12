"""Persistence layer for DiBiDB collections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class PersistenceManager:
    MANIFEST = "manifest.json"
    VECTORS = "vectors.npy"
    HNSW = "hnsw.json"
    IVF = "ivf.json"
    PQ = "pq.npz"

    def __init__(self, base_path: str | Path):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def collection_path(self, name: str) -> Path:
        return self.base_path / name

    def save_collection(self, name: str, state: dict[str, Any]) -> Path:
        path = self.collection_path(name)
        path.mkdir(parents=True, exist_ok=True)
        store = state["store"]
        save_json(
            path / self.MANIFEST,
            {
                "name": name,
                "dimension": store.dimension,
                "ids": store.ids,
                "metadata": store.to_dict()["metadata"],
                "index_type": state.get("index_type", "flat"),
                "index_config": state.get("index_config", {}),
            },
        )
        np.save(path / self.VECTORS, store.vectors)
        if state.get("hnsw") is not None:
            save_json(path / self.HNSW, state["hnsw"].to_dict())
        if state.get("ivf") is not None:
            ivf = state["ivf"]
            save_json(path / self.IVF, ivf.to_dict())
            np.save(path / "ivf_centroids.npy", ivf.centroids)
        if state.get("pq") is not None:
            pq = state["pq"]
            np.savez(path / self.PQ, codebooks=pq.codebooks, codes=pq.codes, nbits=np.array([pq.nbits]))
        return path

    def load_collection(self, name: str) -> dict[str, Any]:
        path = self.collection_path(name)
        if not path.exists():
            raise FileNotFoundError(f"collection '{name}' not found at {path}")

        from dibidb.storage import VectorStore

        manifest = load_json(path / self.MANIFEST)
        vectors = np.load(path / self.VECTORS)
        store = VectorStore(manifest["dimension"])
        for i, vector_id in enumerate(manifest["ids"]):
            store.upsert(vector_id, vectors[i], manifest.get("metadata", {}).get(vector_id, {}))

        state: dict[str, Any] = {
            "name": name,
            "store": store,
            "index_type": manifest.get("index_type", "flat"),
            "index_config": manifest.get("index_config", {}),
            "hnsw": None,
            "ivf": None,
            "pq": None,
        }

        if (path / self.HNSW).exists():
            from dibidb.hnsw import HNSWIndex

            state["hnsw"] = HNSWIndex.from_dict(load_json(path / self.HNSW))
        if (path / self.IVF).exists():
            from dibidb.ivf import IVFIndex

            ivf_data = load_json(path / self.IVF)
            centroids_path = path / "ivf_centroids.npy"
            if centroids_path.exists():
                ivf_data["centroids"] = np.load(centroids_path)
            state["ivf"] = IVFIndex.from_dict(ivf_data)
        if (path / self.PQ).exists():
            from dibidb.pq import PQIndex

            data = np.load(path / self.PQ)
            nbits = int(data["nbits"][0]) if "nbits" in data else 8
            state["pq"] = PQIndex.from_arrays(data["codebooks"], data["codes"], nbits=nbits)
        return state

    def list_collections(self) -> list[str]:
        if not self.base_path.exists():
            return []
        return sorted(p.name for p in self.base_path.iterdir() if p.is_dir() and (p / self.MANIFEST).exists())

    def delete_collection(self, name: str) -> bool:
        path = self.collection_path(name)
        if not path.exists():
            return False
        for item in sorted(path.rglob("*"), reverse=True):
            if item.is_file():
                item.unlink()
            elif item.is_dir():
                item.rmdir()
        path.rmdir()
        return True
