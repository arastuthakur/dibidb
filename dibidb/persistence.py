"""Atomic collection snapshots with support for legacy JSON/NumPy files."""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

import numpy as np

from dibidb.hnsw import HNSWIndex
from dibidb.ivf import IVFIndex
from dibidb.pq import PQIndex
from dibidb.storage import VectorStore
from dibidb.validation import validate_collection_name

logger = logging.getLogger(__name__)


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


class PersistenceManager:
    SNAPSHOT = "snapshot.npz"
    MANIFEST = "manifest.json"
    VECTORS = "vectors.npy"
    HNSW = "hnsw.json"
    IVF = "ivf.json"
    PQ = "pq.npz"
    CENTROIDS = "ivf_centroids.npy"

    def __init__(self, base_path: str | Path):
        self.base_path = Path(base_path).resolve()

    def collection_path(self, name: str) -> Path:
        path = self.base_path / validate_collection_name(name)
        self._check_entry(path)
        return path

    @staticmethod
    def _check_entry(path: Path) -> None:
        # Also rejects junctions and differently cased aliases on Windows.
        if path.is_symlink() or str(path.resolve()) != str(path):
            raise ValueError("collection storage must use ordinary paths")

    def _stored_file(self, path: Path, filename: str) -> Path:
        file = path / filename
        self._check_entry(file)
        return file

    def save_collection(self, name: str, state: dict[str, Any]) -> Path:
        path = self.collection_path(name)
        destination = self._stored_file(path, self.SNAPSHOT)
        store = state["store"]
        manifest = {
            "format": 1,
            "name": name,
            "dimension": store.dimension,
            "ids": store.ids,
            "metadata": store.metadata_snapshot(),
            "index_type": state["index_type"],
            "index_config": state["index_config"],
        }
        arrays = {"vectors": store.vectors}
        if state["hnsw"] is not None:
            manifest["hnsw"] = state["hnsw"].to_dict()
        if state["ivf"] is not None:
            manifest["ivf"] = state["ivf"].to_dict()
            manifest["ivf"].pop("centroids")
            arrays["ivf_centroids"] = state["ivf"].centroids
        if state["pq"] is not None and state["pq"].trained:
            arrays["pq_codebooks"] = state["pq"].codebooks
            arrays["pq_codes"] = state["pq"].codes
        arrays["manifest"] = np.frombuffer(json.dumps(manifest, allow_nan=False).encode("utf-8"), dtype=np.uint8)
        path.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path, prefix=".snapshot-", delete=False) as file:
                temporary = Path(file.name)
                np.savez(file, **arrays)
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return path

    def load_collection(self, name: str) -> dict[str, Any]:
        path = self.collection_path(name)
        snapshot = self._stored_file(path, self.SNAPSHOT)
        if snapshot.is_file():
            with np.load(snapshot, allow_pickle=False) as data:
                manifest = json.loads(data["manifest"].tobytes())
                if manifest.get("format") != 1:
                    raise ValueError("unsupported collection snapshot format")
                state = self._load_store(name, manifest, data["vectors"])
                if "hnsw" in manifest:
                    state["hnsw"] = HNSWIndex.from_dict(manifest["hnsw"])
                if "ivf" in manifest:
                    ivf = manifest["ivf"]
                    if "ivf_centroids" in data:
                        ivf["centroids"] = data["ivf_centroids"]
                    state["ivf"] = IVFIndex.from_dict(ivf)
                if "pq_codebooks" in data:
                    state["pq"] = PQIndex.from_arrays(
                        data["pq_codebooks"], data["pq_codes"],
                        nbits=state["index_config"].get("pq_nbits", 8),
                    )
                return state
        return self._load_legacy(name, path)

    @staticmethod
    def _load_store(name: str, manifest: dict[str, Any], vectors: np.ndarray) -> dict[str, Any]:
        dimension = manifest["dimension"]
        ids = manifest["ids"]
        if manifest.get("name") != name or vectors.shape != (len(ids), dimension):
            raise ValueError("collection manifest does not match the stored vectors")
        if any(not isinstance(vector_id, str) or not vector_id for vector_id in ids) or len(set(ids)) != len(ids):
            raise ValueError("invalid vector IDs in collection snapshot")
        if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
            raise ValueError("invalid float32 vectors in collection snapshot")
        metadata = manifest.get("metadata", {})
        if not isinstance(metadata, dict) or any(not isinstance(record, dict) for record in metadata.values()):
            raise ValueError("invalid metadata in collection snapshot")
        store = VectorStore(dimension)
        store.load_rows(ids, vectors, metadata)
        return {
            "store": store,
            "index_type": manifest.get("index_type", "flat"),
            "index_config": manifest.get("index_config", {}),
        }

    def _load_legacy(self, name: str, path: Path) -> dict[str, Any]:
        manifest = load_json(self._stored_file(path, self.MANIFEST))
        vectors = np.load(self._stored_file(path, self.VECTORS), allow_pickle=False)
        state = self._load_store(name, manifest, vectors)
        index_type = state["index_type"]
        if index_type == "hnsw":
            graph = self._stored_file(path, self.HNSW)
            if graph.is_file():
                state["hnsw"] = HNSWIndex.from_dict(load_json(graph))
        if index_type in {"ivf", "ivf_pq"}:
            lists = self._stored_file(path, self.IVF)
            if lists.is_file():
                ivf = load_json(lists)
                centroids = self._stored_file(path, self.CENTROIDS)
                if centroids.is_file():
                    ivf["centroids"] = np.load(centroids, allow_pickle=False)
                state["ivf"] = IVFIndex.from_dict(ivf)
        if index_type == "ivf_pq":
            codes = self._stored_file(path, self.PQ)
            if codes.is_file():
                with np.load(codes, allow_pickle=False) as data:
                    if data["codebooks"].size:
                        nbits = int(data["nbits"][0]) if "nbits" in data else 8
                        state["pq"] = PQIndex.from_arrays(data["codebooks"], data["codes"], nbits=nbits)
        return state

    def _has_collection(self, path: Path) -> bool:
        return self._stored_file(path, self.SNAPSHOT).is_file() or (
            self._stored_file(path, self.MANIFEST).is_file()
            and self._stored_file(path, self.VECTORS).is_file()
        )

    def list_collections(self) -> list[str]:
        if not self.base_path.exists():
            return []
        names = []
        for entry in self.base_path.iterdir():
            try:
                path = self.collection_path(entry.name)
                if self._has_collection(path):
                    names.append(entry.name)
            except ValueError:
                continue
        return sorted(names)

    def delete_collection(self, name: str) -> bool:
        path = self.collection_path(name)
        if not self._has_collection(path):
            return False
        removed = self.base_path / f".deleted-{uuid4().hex}"
        path.rename(removed)
        try:
            shutil.rmtree(removed)
        except OSError:
            logger.exception("Could not clean up removed collection directory %s", removed.name)
        return True
