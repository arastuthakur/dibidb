# DiBiDB

A from-scratch vector database by **Arastu Thakur** implementing embeddings storage, HNSW, IVF, PQ, cosine similarity, metadata filtering, persistence, and a documented REST API.

Repository: https://github.com/arastuthakur/dibidb

License: No license. All rights reserved unless the repository owner adds a license later.

## Features

| Component | Description |
|-----------|-------------|
| **Embeddings storage** | In-memory store with IDs, normalized vectors, and metadata |
| **HNSW** | Hierarchical Navigable Small World graph for fast ANN search |
| **IVF** | Inverted File index with k-means clustering |
| **PQ** | Product Quantization for compressed vector codes |
| **Cosine similarity** | L2-normalized dot product as the distance metric |
| **Persistence** | Save/load collections to disk (JSON + NumPy) |
| **Metadata filters** | `$and`, `$or`, `$not`, range, membership, and contains filters with pre/post strategy |
| **REST API** | FastAPI server for all operations, reindexing, and recall evaluation |

## Quick Start

```bash
git clone https://github.com/arastuthakur/dibidb.git
cd dibidb
pip install -r requirements.txt
pytest tests/ -v
uvicorn api.main:app --reload --port 8000
```

Open the interactive API documentation:

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Raw OpenAPI schema: http://localhost:8000/openapi.json

The Swagger UI includes endpoint groups, request examples, filter examples, and a built-in "Try it out" flow.

## Python Usage

```python
from dibidb import VectorDatabase
from dibidb.database import IndexConfig, IndexType

db = VectorDatabase("docs", 4, IndexConfig(index_type=IndexType.HNSW))
db.insert("doc-1", [1.0, 0.0, 0.0, 0.0], {"tenant": "acme"})
results = db.search([1.0, 0.0, 0.0, 0.0], k=1)
```

## Index Types

- `flat` — exact brute-force cosine search (baseline)
- `hnsw` — graph-based approximate search
- `ivf` — cluster-based inverted file search
- `ivf_pq` — IVF coarse filtering + PQ compressed reranking

## Why not just FAISS?

FAISS is excellent, but it can be awkward for a learning/project environment: Windows installs are brittle, metadata filters are not native, collection persistence needs extra glue, and switching index strategies usually means writing orchestration around the library. This implementation keeps the core ideas visible and portable:

- HNSW, IVF, and PQ are implemented in Python/NumPy for readability.
- Metadata filtering is first-class, with pre-filtering for selective filters and post-filtering with exact top-up for broad filters.
- Collections persist as inspectable manifests plus NumPy arrays.
- The API can reindex a live collection between `flat`, `hnsw`, `ivf`, and `ivf_pq`.

## API Examples

Recommended Swagger workflow:

1. `POST /collections` to create a collection.
2. `POST /collections/{name}/vectors/batch` to insert sample vectors.
3. `POST /collections/{name}/search` to run nearest-neighbor or filtered search.
4. `POST /collections/{name}/reindex` to switch between `flat`, `hnsw`, `ivf`, and `ivf_pq`.
5. `POST /collections/{name}/recall` to measure approximate recall against brute-force search.

### Create a collection

```bash
curl -X POST http://localhost:8000/collections \
  -H "Content-Type: application/json" \
  -d '{"name": "docs", "dimension": 128, "index_type": "hnsw"}'
```

### Insert vectors

```bash
curl -X POST http://localhost:8000/collections/docs/vectors \
  -H "Content-Type: application/json" \
  -d '{"id": "doc1", "vector": [...], "metadata": {"title": "Hello"}}'
```

### Search

```bash
curl -X POST http://localhost:8000/collections/docs/search \
  -H "Content-Type: application/json" \
  -d '{"vector": [...], "k": 5}'
```

### Filtered search

```bash
curl -X POST http://localhost:8000/collections/docs/search \
  -H "Content-Type: application/json" \
  -d '{
    "vector": [...],
    "k": 5,
    "filter": {"tenant": "acme", "year": {"$gte": 2024}},
    "filter_strategy": "auto"
  }'
```

### Reindex a collection

```bash
curl -X POST http://localhost:8000/collections/docs/reindex \
  -H "Content-Type: application/json" \
  -d '{"index_type": "ivf_pq", "ivf_nlist": 16, "ivf_nprobe": 4, "pq_m": 8}'
```

### Evaluate recall

```bash
curl -X POST http://localhost:8000/collections/docs/recall \
  -H "Content-Type: application/json" \
  -d '{"queries": [[...], [...]], "k": 10}'
```

### Persist to disk

```bash
curl -X POST http://localhost:8000/collections/docs/save
```

## Project Structure

```
dibidb/
├── api/main.py           # FastAPI REST server
├── dibidb/
│   ├── storage.py        # Embeddings storage
│   ├── similarity.py     # Cosine similarity
│   ├── hnsw.py           # HNSW index
│   ├── ivf.py            # IVF index
│   ├── pq.py             # Product Quantization
│   ├── persistence.py    # Disk save/load
│   └── database.py       # Main orchestrator
└── tests/
```

## Environment

| Variable | Default | Description |
|----------|---------|-------------|
| `VECTOR_DB_DATA` | `./data` | Persistence directory |

## Author

Arastu Thakur

GitHub: https://github.com/arastuthakur

## License

No license. This repository does not grant reuse rights unless a license is added by the owner.
