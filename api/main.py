"""REST API for the vector database."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from dibidb.database import IndexConfig, IndexType, VectorDatabase
from dibidb.eval import evaluate_recall_with_ground_truth
from dibidb.persistence import PersistenceManager

DATA_DIR = os.environ.get("VECTOR_DB_DATA", "./data")
persistence = PersistenceManager(DATA_DIR)
collections: dict[str, VectorDatabase] = {}

API_DESCRIPTION = """
DiBiDB is a small, from-scratch vector database service by Arastu Thakur.

It stores embedding vectors with metadata, supports exact cosine search,
approximate search through HNSW and IVF, compressed IVF+PQ search, disk
persistence, metadata filtering, collection reindexing, and recall evaluation.

Use this Swagger UI to create a collection, insert vectors, search them, and
switch index strategies without leaving the browser.
"""

OPENAPI_TAGS = [
    {"name": "System", "description": "Health and service metadata."},
    {"name": "Collections", "description": "Create, inspect, delete, and reindex vector collections."},
    {"name": "Vectors", "description": "Insert, list, fetch, and delete stored embeddings."},
    {"name": "Search", "description": "Cosine similarity search with optional metadata filters."},
    {"name": "Persistence", "description": "Save and load collections from disk."},
    {"name": "Evaluation", "description": "Compare approximate indexes against exact brute-force search."},
]


class CreateCollectionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "name": "docs",
                    "dimension": 4,
                    "index_type": "hnsw",
                    "hnsw_m": 16,
                    "hnsw_ef_construction": 200,
                    "hnsw_ef_search": 50,
                    "auto_persist": True,
                },
                {
                    "name": "compressed_docs",
                    "dimension": 16,
                    "index_type": "ivf_pq",
                    "ivf_nlist": 8,
                    "ivf_nprobe": 4,
                    "pq_m": 8,
                    "pq_nbits": 8,
                },
            ]
        }
    )

    name: str = Field(description="Unique collection name.")
    dimension: int = Field(gt=0, description="Embedding dimension. Every vector in the collection must match this.")
    index_type: IndexType = Field(default=IndexType.FLAT, description="Index strategy used for search.")
    hnsw_m: int = Field(default=16, gt=0, description="Maximum HNSW neighbors per graph layer.")
    hnsw_ef_construction: int = Field(default=200, gt=0, description="HNSW construction candidate breadth.")
    hnsw_ef_search: int = Field(default=50, gt=0, description="Default HNSW search candidate breadth.")
    ivf_nlist: int = Field(default=8, gt=0, description="Number of IVF coarse clusters.")
    ivf_nprobe: int = Field(default=4, gt=0, description="Number of IVF clusters to probe per query.")
    pq_m: int = Field(default=8, gt=0, description="Number of product-quantization subspaces.")
    pq_nbits: int = Field(default=8, ge=1, le=8, description="Bits per PQ code. Codes are stored as uint8.")
    auto_persist: bool = Field(default=False, description="Automatically save the collection after mutations.")
    filter_selectivity_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Auto filter strategy threshold. Lower selectivity uses pre-filtering.",
    )


class InsertVectorRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "doc-1",
                "vector": [0.95, 0.1, 0.0, 0.0],
                "metadata": {"tenant": "acme", "title": "Vector databases", "year": 2026},
            }
        }
    )

    id: str = Field(description="Application-defined vector ID. Reusing an ID updates the vector.")
    vector: list[float] = Field(description="Embedding values with the same length as the collection dimension.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="JSON metadata used for filtering/results.")


class BatchInsertRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "vectors": [
                    {"id": "doc-1", "vector": [1.0, 0.0, 0.0, 0.0], "metadata": {"tenant": "acme"}},
                    {"id": "doc-2", "vector": [0.0, 1.0, 0.0, 0.0], "metadata": {"tenant": "globex"}},
                ],
                "retrain": True,
            }
        }
    )

    vectors: list[InsertVectorRequest] = Field(description="Vectors to insert or update.")
    retrain: bool = Field(default=True, description="Rebuild approximate indexes after the batch insert.")


class SearchRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "vector": [1.0, 0.0, 0.0, 0.0],
                "k": 5,
                "ef": 80,
                "filter": {"tenant": "acme", "year": {"$gte": 2024}},
                "filter_strategy": "auto",
            }
        }
    )

    vector: list[float] = Field(description="Query embedding.")
    k: int = Field(default=10, gt=0, description="Maximum number of nearest neighbors to return.")
    ef: int | None = Field(default=None, gt=0, description="Optional per-query HNSW/IVF_PQ candidate breadth.")
    filter: dict[str, Any] | None = Field(
        default=None,
        description="Metadata filter using operators like $and, $or, $gt, $gte, $in, $contains, and $exists.",
    )
    filter_strategy: str = Field(
        default="auto",
        pattern="^(auto|pre|post)$",
        description="Filter mode: pre-filter exactly, post-filter ANN results, or choose automatically.",
    )


class ReindexRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "index_type": "ivf_pq",
                "ivf_nlist": 16,
                "ivf_nprobe": 4,
                "pq_m": 8,
                "pq_nbits": 8,
            }
        }
    )

    index_type: IndexType = Field(description="Target index type.")
    hnsw_m: int = Field(default=16, gt=0, description="Maximum HNSW neighbors per graph layer.")
    hnsw_ef_construction: int = Field(default=200, gt=0, description="HNSW construction candidate breadth.")
    hnsw_ef_search: int = Field(default=50, gt=0, description="Default HNSW search candidate breadth.")
    ivf_nlist: int = Field(default=8, gt=0, description="Number of IVF coarse clusters.")
    ivf_nprobe: int = Field(default=4, gt=0, description="Number of IVF clusters to probe per query.")
    pq_m: int = Field(default=8, gt=0, description="Number of product-quantization subspaces.")
    pq_nbits: int = Field(default=8, ge=1, le=8, description="Bits per PQ code. Codes are stored as uint8.")
    auto_persist: bool = Field(default=False, description="Automatically save the collection after mutations.")
    filter_selectivity_threshold: float = Field(default=0.3, ge=0.0, le=1.0)


class RecallRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "queries": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                "k": 10,
            }
        }
    )

    queries: list[list[float]] = Field(description="Query embeddings to evaluate.")
    k: int = Field(default=10, gt=0, description="Recall cutoff.")


class SearchResultResponse(BaseModel):
    id: str = Field(description="Vector ID.")
    score: float = Field(description="Cosine similarity score or ANN approximation score.")
    metadata: dict[str, Any] = Field(description="Stored metadata.")


def _get_collection(name: str) -> VectorDatabase:
    if name not in collections:
        raise HTTPException(status_code=404, detail=f"collection '{name}' not found")
    return collections[name]


@asynccontextmanager
async def lifespan(app: FastAPI):
    for name in persistence.list_collections():
        try:
            collections[name] = VectorDatabase.load(name, DATA_DIR)
        except Exception:
            pass
    yield


app = FastAPI(
    title="DiBiDB API",
    description=API_DESCRIPTION,
    version="1.0.0",
    contact={
        "name": "Arastu Thakur",
        "url": "https://github.com/arastuthakur/dibidb",
    },
    license_info={
        "name": "No license",
        "url": "https://github.com/arastuthakur/dibidb",
    },
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    swagger_ui_parameters={
        "defaultModelsExpandDepth": 1,
        "defaultModelExpandDepth": 2,
        "displayRequestDuration": True,
        "filter": True,
        "tryItOutEnabled": True,
    },
    openapi_tags=OPENAPI_TAGS,
    lifespan=lifespan,
)


@app.get(
    "/health",
    tags=["System"],
    summary="Check service health",
    description="Returns a lightweight status response for uptime checks.",
)
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get(
    "/collections",
    tags=["Collections"],
    summary="List collections",
    description="Lists collection names known in memory or saved on disk.",
)
def list_collections() -> dict[str, list[str]]:
    names = sorted(set(persistence.list_collections()) | set(collections.keys()))
    return {"collections": names}


@app.post(
    "/collections",
    status_code=201,
    tags=["Collections"],
    summary="Create a collection",
    description="Creates an empty vector collection with the selected index configuration.",
)
def create_collection(req: CreateCollectionRequest) -> dict[str, Any]:
    if req.name in collections:
        raise HTTPException(status_code=409, detail=f"collection '{req.name}' already exists")

    config = IndexConfig(
        index_type=req.index_type,
        hnsw_m=req.hnsw_m,
        hnsw_ef_construction=req.hnsw_ef_construction,
        hnsw_ef_search=req.hnsw_ef_search,
        ivf_nlist=req.ivf_nlist,
        ivf_nprobe=req.ivf_nprobe,
        pq_m=req.pq_m,
        pq_nbits=req.pq_nbits,
        auto_persist=req.auto_persist,
        filter_selectivity_threshold=req.filter_selectivity_threshold,
    )

    try:
        db = VectorDatabase(req.name, req.dimension, config, persistence_path=DATA_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    collections[req.name] = db
    return db.stats()


@app.get(
    "/collections/{name}",
    tags=["Collections"],
    summary="Get collection stats",
    description="Returns dimensions, vector count, index type, and index training state.",
)
def get_collection_stats(name: str) -> dict[str, Any]:
    return _get_collection(name).stats()


@app.delete(
    "/collections/{name}",
    status_code=204,
    tags=["Collections"],
    summary="Delete a collection",
    description="Deletes a collection from memory and disk if present.",
)
def delete_collection(name: str) -> None:
    existed_in_memory = collections.pop(name, None) is not None
    existed_on_disk = persistence.delete_collection(name)
    if not existed_in_memory and not existed_on_disk:
        raise HTTPException(status_code=404, detail=f"collection '{name}' not found")


@app.post(
    "/collections/{name}/reindex",
    tags=["Collections"],
    summary="Rebuild collection index",
    description="Migrates an existing collection to another index type without losing vectors or metadata.",
)
def reindex_collection(name: str, req: ReindexRequest) -> dict[str, Any]:
    db = _get_collection(name)
    config = IndexConfig(
        index_type=req.index_type,
        hnsw_m=req.hnsw_m,
        hnsw_ef_construction=req.hnsw_ef_construction,
        hnsw_ef_search=req.hnsw_ef_search,
        ivf_nlist=req.ivf_nlist,
        ivf_nprobe=req.ivf_nprobe,
        pq_m=req.pq_m,
        pq_nbits=req.pq_nbits,
        auto_persist=req.auto_persist,
        filter_selectivity_threshold=req.filter_selectivity_threshold,
    )
    try:
        return db.reindex(config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/collections/{name}/vectors",
    status_code=201,
    tags=["Vectors"],
    summary="Insert or update one vector",
    description="Stores a vector and optional metadata. If the ID already exists, the vector is updated.",
)
def insert_vector(name: str, req: InsertVectorRequest) -> dict[str, Any]:
    db = _get_collection(name)
    if len(req.vector) != db.store.dimension:
        raise HTTPException(
            status_code=400,
            detail=f"vector dimension {len(req.vector)} != collection dimension {db.store.dimension}",
        )
    db.insert(req.id, req.vector, req.metadata)
    return {"id": req.id, "count": len(db.store)}


@app.post(
    "/collections/{name}/vectors/batch",
    status_code=201,
    tags=["Vectors"],
    summary="Insert or update vectors in bulk",
    description="Stores multiple vectors and optionally retrains approximate indexes after the batch.",
)
def insert_vectors_batch(name: str, req: BatchInsertRequest) -> dict[str, Any]:
    db = _get_collection(name)
    items = [{"id": v.id, "vector": v.vector, "metadata": v.metadata} for v in req.vectors]
    for item in items:
        if len(item["vector"]) != db.store.dimension:
            raise HTTPException(status_code=400, detail=f"vector dimension mismatch for id '{item['id']}'")
    count = db.insert_batch(items, retrain=req.retrain)
    return {"inserted": count, "count": len(db.store)}


@app.get(
    "/collections/{name}/vectors",
    tags=["Vectors"],
    summary="List vectors",
    description="Returns vector IDs and metadata with pagination. Raw vector values are available from the fetch endpoint.",
)
def list_vectors(name: str, offset: int = 0, limit: int = 100) -> dict[str, Any]:
    db = _get_collection(name)
    results = db.list_vectors(offset=offset, limit=limit)
    return {
        "count": len(db.store),
        "offset": max(0, offset),
        "limit": max(1, min(limit, 1000)),
        "vectors": [
            SearchResultResponse(id=r.id, score=r.score, metadata=r.metadata)
            for r in results
        ],
    }


@app.get(
    "/collections/{name}/vectors/{vector_id}",
    tags=["Vectors"],
    summary="Fetch one vector",
    description="Returns the stored normalized vector values and metadata for a vector ID.",
)
def get_vector(name: str, vector_id: str) -> dict[str, Any]:
    db = _get_collection(name)
    record = db.get(vector_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"vector '{vector_id}' not found")
    stored = db.store.get(vector_id)
    return {
        "id": record.id,
        "vector": stored.vector.tolist() if stored else [],
        "metadata": record.metadata,
    }


@app.delete(
    "/collections/{name}/vectors/{vector_id}",
    status_code=204,
    tags=["Vectors"],
    summary="Delete one vector",
    description="Deletes a vector by ID and updates the active index.",
)
def delete_vector(name: str, vector_id: str) -> None:
    if not _get_collection(name).delete(vector_id):
        raise HTTPException(status_code=404, detail=f"vector '{vector_id}' not found")


@app.post(
    "/collections/{name}/search",
    tags=["Search"],
    summary="Search nearest vectors",
    description=(
        "Runs cosine-similarity search using the collection index. "
        "Metadata filters support equality, range, membership, contains, exists, and boolean operators."
    ),
)
def search(name: str, req: SearchRequest) -> dict[str, list[SearchResultResponse]]:
    db = _get_collection(name)
    if len(req.vector) != db.store.dimension:
        raise HTTPException(
            status_code=400,
            detail=f"query dimension {len(req.vector)} != collection dimension {db.store.dimension}",
        )
    try:
        results = db.search(
            req.vector,
            k=req.k,
            ef=req.ef,
            filter=req.filter,
            filter_strategy=req.filter_strategy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "results": [
            SearchResultResponse(id=r.id, score=r.score, metadata=r.metadata)
            for r in results
        ]
    }


@app.post(
    "/collections/{name}/recall",
    tags=["Evaluation"],
    summary="Evaluate recall@k",
    description="Compares current index search results against exact brute-force cosine search.",
)
def evaluate_recall(name: str, req: RecallRequest) -> dict[str, float]:
    db = _get_collection(name)
    if any(len(query) != db.store.dimension for query in req.queries):
        raise HTTPException(status_code=400, detail="all queries must match collection dimension")
    return evaluate_recall_with_ground_truth(db, np.asarray(req.queries, dtype=np.float32), k=req.k)


@app.post(
    "/collections/{name}/save",
    tags=["Persistence"],
    summary="Save collection",
    description="Persists collection manifest, vectors, metadata, and index files to disk.",
)
def save_collection(name: str) -> dict[str, str]:
    db = _get_collection(name)
    try:
        path = db.save()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"name": name, "path": path}


@app.post(
    "/collections/{name}/load",
    tags=["Persistence"],
    summary="Load collection",
    description="Loads a previously saved collection from disk into memory.",
)
def load_collection(name: str) -> dict[str, Any]:
    try:
        collections[name] = VectorDatabase.load(name, DATA_DIR)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return collections[name].stats()
