# DiBiDB for Node.js

A dependency-free Node.js client for the [DiBiDB vector database](https://github.com/arastuthakur/dibidb). It includes TypeScript declarations and supports ESM and CommonJS on Node.js 22.14 or newer. Start a DiBiDB Python server before using the client.

```bash
npm install dibidb
```

```javascript
import { DiBiDBClient, DiBiDBError } from "dibidb";

const db = new DiBiDBClient({
  baseUrl: "http://127.0.0.1:8000",
  apiKey: process.env.DIBIDB_API_KEY,
  timeoutMs: 30_000,
});

await db.createCollection({ name: "docs", dimension: 3, index_type: "hnsw" });
await db.upsert("docs", { id: "intro", vector: [1, 0, 0], metadata: { year: 2026 } });

try {
  const { results } = await db.search("docs", {
    vector: [1, 0, 0],
    k: 1,
    filter: { year: { $gte: 2025 } },
  });
  console.log(results);
} catch (error) {
  if (error instanceof DiBiDBError) console.error(error.status, error.detail);
  else throw error;
}
```

`DiBiDBError` exposes HTTP status and server error details. Connection failures and timeouts propagate as fetch errors. When using an API key with a remote server, use an HTTPS base URL.

| Operations | Methods |
| --- | --- |
| Service | `health()` |
| Collections | `listCollections()`, `createCollection()`, `getCollection()`, `deleteCollection()`, `reindex()` |
| Vectors | `upsert()`, `upsertBatch()`, `listVectors()`, `getVector()`, `deleteVector()` |
| Search | `search()`, `evaluateRecall()` |
| Persistence | `saveCollection()`, `loadCollection()` |

Copyright Arastu Thakur. All rights reserved.
