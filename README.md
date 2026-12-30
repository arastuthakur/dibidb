# DiBiDB

[![CI](https://github.com/arastuthakur/dibidb/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/arastuthakur/dibidb/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/dibidb?label=PyPI)](https://pypi.org/project/dibidb/)
[![npm](https://img.shields.io/npm/v/dibidb?label=npm)](https://www.npmjs.com/package/dibidb)

DiBiDB is a vector database built in Python and NumPy. It runs inside a Python process or behind a REST API with a typed Node.js client. Store embeddings with JSON metadata, find similar records, and switch between exact and approximate indexes on the same collection.

[Python quickstart](#query-from-python) · [Node.js quickstart](#query-from-nodejs) · [Indexes](#pick-an-index) · [Benchmarks](#benchmarks)

## Query from Python

Install with Python 3.10 or newer.

```bash
python -m pip install dibidb
```

Search for the nearest document among records tagged with `topic: databases`.

```python
from dibidb import VectorDatabase

db = VectorDatabase("docs", dimension=3, persistence_path="./data")
db.insert_batch([
    {"id": "vector-search", "vector": [1, 0, 0], "metadata": {"topic": "databases"}},
    {"id": "index-tuning", "vector": [0.9, 0.1, 0], "metadata": {"topic": "databases"}},
    {"id": "cooking", "vector": [0, 0, 1], "metadata": {"topic": "food"}},
])

matches = db.search([1, 0, 0], k=2, filter={"topic": "databases"})
print([(match.id, round(match.score, 3)) for match in matches])
# [('vector-search', 1.0), ('index-tuning', 0.994)]

db.save()
restored = VectorDatabase.load("docs", "./data")
```

## Query from Node.js

Start the REST server from the Python package.

```bash
dibidb --data-dir ./data
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try the API in your browser. The server also provides [ReDoc](http://127.0.0.1:8000/redoc) and a machine-readable [OpenAPI schema](http://127.0.0.1:8000/openapi.json).

In a Node.js 22.14+ project, install the client.

```bash
npm install dibidb
```

Save this example as `demo.mjs` and run it with `node demo.mjs`.

```javascript
import { DiBiDBClient } from "dibidb";

const db = new DiBiDBClient({ apiKey: process.env.DIBIDB_API_KEY });
await db.createCollection({ name: "notes", dimension: 3, index_type: "hnsw" });
await db.upsert("notes", { id: "first", vector: [1, 0, 0], metadata: { pinned: true } });

const { results } = await db.search("notes", {
  vector: [1, 0, 0],
  k: 1,
  filter: { pinned: true },
});
console.log(results.map(({ id, score }) => ({ id, score })));
```

The REST API supports collection and vector management, batch upserts, metadata filters, pagination, reindexing, snapshots, and recall evaluation. See all methods in the [npm client documentation](https://github.com/arastuthakur/dibidb/tree/main/npm#readme).

## Pick an index

| Index | Use it for |
| --- | --- |
| `flat` | Exact cosine similarity and a ground-truth baseline |
| `hnsw` | Low-latency approximate search through a neighborhood graph |
| `ivf` | Searching a configurable number of clusters |
| `ivf_pq` | Reranking IVF candidates with product-quantized codes. The vector dimension must be divisible by `pq_m`. |

Use `reindex` to try a different index on existing vectors. Metadata filters support comparisons, membership, field existence, and nested `$and`, `$or`, and `$not`. Choose `pre` for exact search over the filtered subset, `post` to filter index results and fill gaps with exact matches, or `auto` to select by filter selectivity.

## Benchmarks

Local Windows measurements on seeded, in-memory workloads with one OpenBLAS thread. Search times are medians.

| Workload | Original | v1.0.0 |
| --- | ---: | ---: |
| 12,000 single inserts, 64 dimensions | 7.20 s | **0.22 s** |
| Exact search over 40,000 vectors, 128 dimensions | 94.50 ms | **1.38 ms** |
| HNSW search over 1,200 vectors, 64 dimensions | 8.78 ms | **1.25 ms** |

Recall@10 held steady across all four indexes in this benchmark. Reproduce the measurements from a development install with `python -m scripts.benchmark`.

## Server configuration

| Environment variable | Purpose |
| --- | --- |
| `VECTOR_DB_DATA` | Snapshot directory. Defaults to `./data`. Use `--data-dir` to override it. |
| `DIBIDB_API_KEY` | Bearer token for collection routes. Use at least 32 printable ASCII characters without spaces. Required by the CLI for a non-loopback bind. |

The CLI listens on `127.0.0.1:8000` by default. Use one server process per data directory. Snapshots are written atomically and the loader reads legacy JSON/NumPy collections. Enable `auto_persist` to save successful mutations automatically. Protect remote deployments with HTTPS and refer to the [security policy](https://github.com/arastuthakur/dibidb/blob/main/SECURITY.md) for access and storage details.

The API accepts request bodies up to 8 MiB, vectors up to 16,384 dimensions, batches and search results up to 1,000 entries, and recall requests up to 128 queries. Collection names accept ASCII letters, digits, underscores, hyphens, and dots, start with a letter, digit, or underscore, and are unique regardless of capitalization.

## Develop

```bash
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check .
npm --prefix npm ci --ignore-scripts
npm --prefix npm test
```

The [release runbook](https://github.com/arastuthakur/dibidb/blob/main/RELEASING.md) covers building and publishing to PyPI and npm.

## License

Copyright Arastu Thakur. All rights reserved. See [LICENSE](https://github.com/arastuthakur/dibidb/blob/main/LICENSE).
