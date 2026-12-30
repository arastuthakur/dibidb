# DiBiDB for Node.js

Query a running [DiBiDB vector database](https://github.com/arastuthakur/dibidb) from JavaScript or TypeScript. The client has no runtime dependencies, ships type declarations, and supports ESM and CommonJS on Node.js 22.14 or newer.

## Find your first neighbor

Start a local server with the Python package.

```bash
python -m pip install dibidb
dibidb
```

Install the client in your Node.js project.

```bash
npm install dibidb
```

Save the example as `demo.mjs` and run it with `node demo.mjs`.

```javascript
import { DiBiDBClient } from "dibidb";

const db = new DiBiDBClient({
  baseUrl: "http://127.0.0.1:8000",
  apiKey: process.env.DIBIDB_API_KEY,
});

await db.createCollection({ name: "docs", dimension: 3, index_type: "hnsw" });
await db.upsertBatch("docs", [
  { id: "intro", vector: [1, 0, 0], metadata: { year: 2026 } },
  { id: "archive", vector: [0, 1, 0], metadata: { year: 2022 } },
]);

const { results } = await db.search("docs", {
  vector: [1, 0, 0],
  k: 1,
  filter: { year: { $gte: 2025 } },
});
console.log(results[0].id); // intro
```

## Client methods

| Operations | Methods |
| --- | --- |
| Service | `health()` |
| Collections | `listCollections()`, `createCollection()`, `getCollection()`, `deleteCollection()`, `reindex()` |
| Vectors | `upsert()`, `upsertBatch()`, `listVectors()`, `getVector()`, `deleteVector()` |
| Search | `search()`, `evaluateRecall()` |
| Snapshots | `saveCollection()`, `loadCollection()` |

`DiBiDBError` exposes the server's HTTP status and error details. Connection failures and timeouts propagate as fetch errors. Set `timeoutMs` to override the 30-second timeout, and use HTTPS when sending an API key to a remote server.

Copyright Arastu Thakur. All rights reserved.
