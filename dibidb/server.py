"""REST API for the vector database."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from zipfile import BadZipFile

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dibidb import __version__
from dibidb.database import IndexConfig, IndexType, VectorDatabase
from dibidb.eval import evaluate_recall_with_ground_truth
from dibidb.http_security import BodyLimit, is_local_request
from dibidb.persistence import PersistenceManager
from dibidb.validation import validate_collection_name, vector_array

logger = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)
Vector = Annotated[list[Annotated[float, Field(allow_inf_nan=False, ge=-3.4028234663852886e38, le=3.4028234663852886e38)]], Field(min_length=1, max_length=16384)]


async def collection_access(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
):
    key = request.app.state.api_key
    if key is not None:
        if credentials is None or not hmac.compare_digest(credentials.credentials.encode("utf-8"), key):
            raise HTTPException(401, "Valid bearer token required", headers={"WWW-Authenticate": "Bearer"})
    elif not is_local_request(request):
        raise HTTPException(403, "Unauthenticated access is restricted to local requests")
    async with request.app.state.lock:
        yield


system = APIRouter()
router = APIRouter(dependencies=[Depends(collection_access)])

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


class IndexOptions(BaseModel):
    hnsw_m: int = Field(default=16, gt=0, le=128)
    hnsw_ef_construction: int = Field(default=200, gt=0, le=4096)
    hnsw_ef_search: int = Field(default=50, gt=0, le=4096)
    ivf_nlist: int = Field(default=8, gt=0, le=1024)
    ivf_nprobe: int = Field(default=4, gt=0, le=1024)
    pq_m: int = Field(default=8, gt=0, le=256)
    pq_nbits: int = Field(default=8, ge=1, le=8)
    auto_persist: bool = False
    filter_selectivity_threshold: float = Field(default=0.3, ge=0.0, le=1.0)

    def index_config(self) -> IndexConfig:
        fields = IndexOptions.model_fields.keys() | {'index_type'}
        return IndexConfig(**self.model_dump(include=fields))


class CreateCollectionRequest(IndexOptions):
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

    name: str = Field(min_length=1, max_length=128, description="Unique collection name.")
    dimension: int = Field(gt=0, le=16384, description="Embedding dimension. Every vector in the collection must match this.")
    index_type: IndexType = Field(default=IndexType.FLAT, description="Index strategy used for search.")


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

    id: str = Field(min_length=1, max_length=256, pattern=r"^[^/\x00-\x1f\x7f\\]+$", description="Application-defined vector ID. Reusing an ID updates the vector.")
    vector: Vector = Field(description="Embedding values with the same length as the collection dimension.")
    metadata: dict[str, JsonValue] = Field(default_factory=dict, description="JSON metadata used for filtering/results.")


def _validate_metadata(item: InsertVectorRequest) -> None:
    if item.id in {".", ".."}:
        raise ValueError("invalid vector ID")
    try:
        json.dumps(item.metadata, allow_nan=False, ensure_ascii=False).encode("utf-8")
        item.id.encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise ValueError("vector ID and metadata must be valid UTF-8 JSON") from exc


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

    vectors: list[InsertVectorRequest] = Field(min_length=1, max_length=1000, description="Vectors to insert or update.")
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

    vector: Vector = Field(description="Query embedding.")
    k: int = Field(default=10, gt=0, le=1000, description="Maximum number of nearest neighbors to return.")
    ef: int | None = Field(default=None, gt=0, le=4096, description="Optional per-query HNSW/IVF_PQ candidate breadth.")
    filter: dict[str, Any] | None = Field(
        default=None,
        description="Metadata filter using operators like $and, $or, $gt, $gte, $in, $contains, and $exists.",
    )
    filter_strategy: Literal["auto", "pre", "post"] = Field(
        default="auto",
        description="Filter mode: pre-filter exactly, post-filter ANN results, or choose automatically.",
    )


class ReindexRequest(IndexOptions):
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


class RecallRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "queries": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                "k": 10,
            }
        }
    )

    queries: list[Vector] = Field(min_length=1, max_length=128, description="Query embeddings to evaluate.")
    k: int = Field(default=10, gt=0, le=1000, description="Recall cutoff.")


class SearchResultResponse(BaseModel):
    id: str = Field(description="Vector ID.")
    score: float = Field(description="Cosine similarity score or ANN approximation score.")
    metadata: dict[str, Any] = Field(description="Stored metadata.")


def _get_collection(request: Request, name: str) -> VectorDatabase:
    validate_collection_name(name)
    try:
        return request.app.state.collections[name]
    except KeyError as exc:
        raise HTTPException(404, "Collection not found") from exc


def _load_saved(name: str, persistence: PersistenceManager) -> VectorDatabase:
    return VectorDatabase.load(name, persistence.base_path)


_LOAD_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, BadZipFile)


@asynccontextmanager
async def lifespan(app: FastAPI):
    persistence = app.state.persistence
    app.state.collections.clear()
    app.state.lock = asyncio.Lock()
    for name in persistence.list_collections():
        try:
            app.state.collections[name] = _load_saved(name, persistence)
        except _LOAD_ERRORS:
            logger.exception("Could not load saved collection %s", name)
    yield
    app.state.collections.clear()


async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    detail = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


async def bad_input(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=400)


def create_app(*, data_dir: str | Path | None = None, api_key: str | None = None) -> FastAPI:
    key = os.environ.get("DIBIDB_API_KEY") if api_key is None else api_key
    if key is not None and (len(key) < 32 or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key)):
        raise ValueError("DIBIDB_API_KEY must be at least 32 printable ASCII characters without whitespace")
    app = FastAPI(
        title="DiBiDB API",
        description=API_DESCRIPTION,
        version=__version__,
        contact={"name": "Arastu Thakur", "url": "https://github.com/arastuthakur/dibidb"},
        license_info={"name": "No license"},
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
    )
    app.state.api_key = key.encode("ascii") if key is not None else None
    app.state.persistence = PersistenceManager(data_dir or os.environ.get("VECTOR_DB_DATA", "./data"))
    app.state.collections = {}
    app.state.lock = asyncio.Lock()
    app.add_exception_handler(RequestValidationError, validation_error)
    app.add_exception_handler(ValueError, bad_input)
    app.add_middleware(BodyLimit)
    app.include_router(system)
    app.include_router(router)
    return app


@system.get(
    "/health",
    tags=["System"],
    summary="Check service health",
    description="Returns a lightweight status response for uptime checks.",
)
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get(
    "/collections",
    tags=["Collections"],
    summary="List collections",
    description="Lists collection names known in memory or saved on disk.",
)
def list_collections(request: Request) -> dict[str, list[str]]:
    state = request.app.state
    names = sorted(set(state.persistence.list_collections()) | set(state.collections))
    return {"collections": names}


@router.post(
    "/collections",
    status_code=201,
    tags=["Collections"],
    summary="Create a collection",
    description="Creates an empty vector collection with the selected index configuration.",
)
def create_collection(request: Request, req: CreateCollectionRequest) -> dict[str, Any]:
    name = validate_collection_name(req.name)
    state = request.app.state
    existing_names = set(state.collections) | set(state.persistence.list_collections())
    if any(existing.casefold() == name.casefold() for existing in existing_names):
        raise HTTPException(409, "Collection already exists")
    state.persistence.collection_path(name)
    db = VectorDatabase(name, req.dimension, req.index_config(), persistence_path=state.persistence.base_path)
    if db.config.auto_persist:
        db.save()
    state.collections[name] = db
    return db.stats()


@router.get(
    "/collections/{name}",
    tags=["Collections"],
    summary="Get collection stats",
    description="Returns dimensions, vector count, index type, and index training state.",
)
def get_collection_stats(request: Request, name: str) -> dict[str, Any]:
    return _get_collection(request, name).stats()


@router.delete(
    "/collections/{name}",
    status_code=204,
    tags=["Collections"],
    summary="Delete a collection",
    description="Deletes a collection from memory and disk if present.",
)
def delete_collection(request: Request, name: str) -> None:
    state = request.app.state
    existed_on_disk = state.persistence.delete_collection(name)
    existed_in_memory = state.collections.pop(name, None) is not None
    if not existed_in_memory and not existed_on_disk:
        raise HTTPException(404, "Collection not found")


@router.post(
    "/collections/{name}/reindex",
    tags=["Collections"],
    summary="Rebuild collection index",
    description="Migrates an existing collection to another index type without losing vectors or metadata.",
)
def reindex_collection(request: Request, name: str, req: ReindexRequest) -> dict[str, Any]:
    db = _get_collection(request, name)
    updates = req.model_fields_set
    if "auto_persist" not in updates:
        req.auto_persist = db.config.auto_persist
    if "filter_selectivity_threshold" not in updates:
        req.filter_selectivity_threshold = db.config.filter_selectivity_threshold
    return db.reindex(req.index_config())


@router.post(
    "/collections/{name}/vectors",
    status_code=201,
    tags=["Vectors"],
    summary="Insert or update one vector",
    description="Stores a vector and optional metadata. If the ID already exists, the vector is updated.",
)
def insert_vector(request: Request, name: str, req: InsertVectorRequest) -> dict[str, Any]:
    db = _get_collection(request, name)
    if len(req.vector) != db.store.dimension:
        raise HTTPException(
            status_code=400,
            detail=f"vector dimension {len(req.vector)} != collection dimension {db.store.dimension}",
        )
    _validate_metadata(req)
    db.insert(req.id, req.vector, req.metadata)
    return {"id": req.id, "count": len(db.store)}


@router.post(
    "/collections/{name}/vectors/batch",
    status_code=201,
    tags=["Vectors"],
    summary="Insert or update vectors in bulk",
    description="Stores multiple vectors and optionally retrains approximate indexes after the batch.",
)
def insert_vectors_batch(request: Request, name: str, req: BatchInsertRequest) -> dict[str, Any]:
    db = _get_collection(request, name)
    for vector in req.vectors:
        _validate_metadata(vector)
    items = [{"id": v.id, "vector": v.vector, "metadata": v.metadata} for v in req.vectors]
    for item in items:
        if len(item["vector"]) != db.store.dimension:
            raise HTTPException(status_code=400, detail=f"vector dimension mismatch for id '{item['id']}'")
    count = db.insert_batch(items, retrain=req.retrain)
    return {"inserted": count, "count": len(db.store)}


@router.get(
    "/collections/{name}/vectors",
    tags=["Vectors"],
    summary="List vectors",
    description="Returns vector IDs and metadata with pagination. Raw vector values are available from the fetch endpoint.",
)
def list_vectors(request: Request, name: str, offset: int = 0, limit: int = 100) -> dict[str, Any]:
    db = _get_collection(request, name)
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


@router.get(
    "/collections/{name}/vectors/{vector_id}",
    tags=["Vectors"],
    summary="Fetch one vector",
    description="Returns the stored normalized vector values and metadata for a vector ID.",
)
def get_vector(request: Request, name: str, vector_id: str) -> dict[str, Any]:
    db = _get_collection(request, name)
    record = db.store.get(vector_id)
    if record is None:
        raise HTTPException(404, "Vector not found")
    return {"id": record.id, "vector": record.vector.tolist(), "metadata": record.metadata}


@router.delete(
    "/collections/{name}/vectors/{vector_id}",
    status_code=204,
    tags=["Vectors"],
    summary="Delete one vector",
    description="Deletes a vector by ID and updates the active index.",
)
def delete_vector(request: Request, name: str, vector_id: str) -> None:
    if not _get_collection(request, name).delete(vector_id):
        raise HTTPException(status_code=404, detail=f"vector '{vector_id}' not found")


@router.post(
    "/collections/{name}/search",
    tags=["Search"],
    summary="Search nearest vectors",
    description=(
        "Runs cosine-similarity search using the collection index. "
        "Metadata filters support equality, range, membership, contains, exists, and boolean operators."
    ),
)
def search(request: Request, name: str, req: SearchRequest) -> dict[str, list[SearchResultResponse]]:
    db = _get_collection(request, name)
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


@router.post(
    "/collections/{name}/recall",
    tags=["Evaluation"],
    summary="Evaluate recall@k",
    description="Compares current index search results against exact brute-force cosine search.",
)
def evaluate_recall(request: Request, name: str, req: RecallRequest) -> dict[str, Any]:
    db = _get_collection(request, name)
    queries = np.stack([vector_array(query, db.store.dimension) for query in req.queries])
    return evaluate_recall_with_ground_truth(db, queries, k=req.k)


@router.post(
    "/collections/{name}/save",
    tags=["Persistence"],
    summary="Save collection",
    description="Persists collection manifest, vectors, metadata, and index files to disk.",
)
def save_collection(request: Request, name: str) -> dict[str, str]:
    db = _get_collection(request, name)
    db.save()
    return {"name": name, "path": name}


@router.post(
    "/collections/{name}/load",
    tags=["Persistence"],
    summary="Load collection",
    description="Loads a previously saved collection from disk into memory.",
)
def load_collection(request: Request, name: str) -> dict[str, Any]:
    validate_collection_name(name)
    state = request.app.state
    try:
        db = _load_saved(name, state.persistence)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Saved collection not found") from exc
    except _LOAD_ERRORS as exc:
        logger.exception("Could not load saved collection %s", name)
        raise HTTPException(409, "Saved collection could not be loaded") from exc
    state.collections[name] = db
    return db.stats()


app = create_app()
