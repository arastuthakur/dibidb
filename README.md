# DiBiDB

DiBiDB is a Python and NumPy vector database by Arastu Thakur. It stores embeddings and JSON metadata, searches by cosine similarity, and can save collections to disk. It runs in-process with Python or as a FastAPI server with a typed Node.js client.

## Python

After publication, install the package on Python 3.10 or later:

```bash
python -m pip install dibidb
```

```python
from dibidb import IndexConfig, IndexType, VectorDatabase

db = VectorDatabase("docs", 3, IndexConfig(index_type=IndexType.HNSW), persistence_path="./data")
db.insert("intro", [1, 0, 0], {"topic": "databases", "year": 2026})
results = db.search([1, 0, 0], k=1, filter={"year": {"$gte": 2025}})
print(results[0].id, results[0].score)
db.save()
```

Call `VectorDatabase.load("docs", "./data")` to restore that collection. Pass `auto_persist=True` to `IndexConfig` to snapshot each successful mutation. Keep a backup of the data directory and serialize writes when using the same Python database from multiple threads.

## REST server

```bash
dibidb --data-dir ./data
```

The CLI listens on `127.0.0.1:8000` by default. Open [Swagger UI](http://127.0.0.1:8000/docs), [ReDoc](http://127.0.0.1:8000/redoc), or [the OpenAPI schema](http://127.0.0.1:8000/openapi.json).

```bash
curl --json '{"name":"docs","dimension":3,"auto_persist":true}' http://127.0.0.1:8000/collections
curl --json '{"id":"intro","vector":[1,0,0],"metadata":{"year":2026}}' http://127.0.0.1:8000/collections/docs/vectors
curl --json '{"vector":[1,0,0],"k":1,"filter":{"year":{"$gte":2025}}}' http://127.0.0.1:8000/collections/docs/search
```

The endpoints cover collection creation, listing, stats, deletion, reindexing, save and load, vector upserts, batch upserts, paginated reads, vector deletion, filtered search, and recall evaluation.

### Access and storage

- Set `DIBIDB_API_KEY` to a randomly generated token of at least 32 printable ASCII characters without spaces. The collection routes then require an `Authorization: Bearer <token>` header. The health endpoint and API documentation are public. The CLI requires a token for a non-loopback bind.
- Set a token whenever the server is reachable through a proxy. Terminate TLS and apply request rate limits at that proxy. One token grants read and write access to every collection. Run a single server process per data directory.
- Set `VECTOR_DB_DATA` or pass `--data-dir` to choose a directory writable only by the server operator. Vectors are stored in memory and persisted as atomic snapshots. The loader can also read legacy JSON and NumPy files. Back up the whole directory before upgrading and keep it out of version control.
- The API caps request bodies at 8 MiB, vector dimension at 16,384, batch size and search results at 1,000, and recall requests at 128 queries. Collection names accept ASCII letters, digits, underscores, hyphens, and dots, with a letter, digit, or underscore first. Names must be unique regardless of capitalization.
- See the [security policy](SECURITY.md) for deployment scope and vulnerability reporting.

## npm client

After publication, install the client on Node.js 22.14 or later:

```bash
npm install dibidb
```

```javascript
import { DiBiDBClient } from "dibidb";

const db = new DiBiDBClient({
  baseUrl: "http://127.0.0.1:8000",
  apiKey: process.env.DIBIDB_API_KEY,
});

const { results } = await db.search("docs", { vector: [1, 0, 0], k: 1 });
console.log(results);
```

The npm package connects to a running DiBiDB REST server. Its [client documentation](npm/README.md) lists the available methods.

## Search and indexing

| Index | When to use it |
| --- | --- |
| `flat` | Exact cosine search and a baseline for recall checks |
| `hnsw` | Approximate similarity search using a neighborhood graph |
| `ivf` | Approximate search that probes a configurable number of clusters |
| `ivf_pq` | IVF with product-quantized candidate reranking. The vector dimension must be divisible by `pq_m`. |

Filters support equality, ranges, membership, contains, field existence, and nested `$and`, `$or`, and `$not` clauses. Use `pre` to search the filtered subset exactly or `post` to filter index results and fill gaps from an exact search. The default `auto` mode selects a strategy based on filter selectivity.

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check .
npm --prefix npm ci --ignore-scripts
npm --prefix npm test
```

Run `python -m scripts.benchmark` from the repo root with the development install to measure indexing time, search latency, and recall on seeded in-memory workloads. Use batch inserts for indexing and especially when auto-persist is enabled.

Follow the [release runbook](RELEASING.md) to build, verify, and publish both distributions.

## License

Copyright Arastu Thakur. All rights reserved. See [LICENSE](LICENSE).
