import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { DiBiDBClient, DiBiDBError } from "dibidb";

const require = createRequire(import.meta.url);
assert.equal(require("dibidb").DiBiDBClient, DiBiDBClient);

const baseUrl = process.env.DIBIDB_TEST_URL;
const client = new DiBiDBClient({ baseUrl, apiKey: process.env.DIBIDB_API_KEY });
assert.deepEqual(await client.health(), { status: "ok" });
await assert.rejects(new DiBiDBClient({ baseUrl }).listCollections(), { name: DiBiDBError.name, status: 401 });
assert.equal((await client.createCollection({ name: "docs", dimension: 2, index_type: "hnsw" })).count, 0);
assert.deepEqual(await client.listCollections(), { collections: ["docs"] });
assert.equal((await client.upsert("docs", { id: "initial", vector: [0, 1] })).count, 1);
assert.equal((await client.upsertBatch("docs", [{ id: "a?", vector: [1, 0], metadata: { public: true } }],
  { retrain: false })).count, 2);
assert.equal((await client.listVectors("docs", { limit: 1 })).vectors.length, 1);
assert.deepEqual(await client.getVector("docs", "a?"), { id: "a?", vector: [1, 0], metadata: { public: true } });
assert.equal((await client.search("docs", { vector: [1, 0], filter: { public: true } })).results[0].id, "a?");
assert.equal((await client.reindex("docs", { index_type: "flat" })).to_index, "flat");
assert.equal((await client.evaluateRecall("docs", { queries: [[1, 0]], k: 1 })).recall_at_k, 1);
assert.equal((await client.saveCollection("docs")).name, "docs");
await client.deleteVector("docs", "initial");
assert.equal((await client.getCollection("docs")).count, 1);
assert.equal((await client.loadCollection("docs")).count, 2);
await client.deleteCollection("docs");
assert.deepEqual(await client.listCollections(), { collections: [] });
