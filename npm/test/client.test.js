import assert from "node:assert/strict";
import { createServer } from "node:http";
import { test } from "node:test";
import { DiBiDBClient, DiBiDBError } from "dibidb";

test("handles authenticated JSON requests and empty responses", async (t) => {
  const requests = [];
  const server = createServer(async (request, response) => {
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    const body = Buffer.concat(chunks).toString("utf8");
    requests.push({ url: request.url, method: request.method, authorization: request.headers.authorization, body });
    if (request.method === "DELETE") {
      response.writeHead(204).end();
    } else {
      response.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify({ id: "a?b" }));
    }
  });
  t.after(() => server.close());
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const apiKey = "unit-test-key-with-at-least-32-characters";
  const client = new DiBiDBClient({ baseUrl: `http://127.0.0.1:${server.address().port}/v1/`, apiKey });

  const record = { id: "a?b", vector: [1, 0] };
  assert.deepEqual(await client.upsert("docs", record), { id: "a?b" });
  assert.equal(await client.deleteVector("docs", record.id), undefined);
  assert.deepEqual(requests, [
    { url: "/v1/collections/docs/vectors", method: "POST", authorization: `Bearer ${apiKey}`, body: JSON.stringify(record) },
    { url: "/v1/collections/docs/vectors/a%3Fb", method: "DELETE", authorization: `Bearer ${apiKey}`, body: "" },
  ]);
});

test("rejects unsafe URLs and credentials, and surfaces API errors", async (t) => {
  const apiKey = "unit-test-key-with-at-least-32-characters";
  assert.throws(() => new DiBiDBClient({ baseUrl: "http://example.org", apiKey }), /HTTPS/u);
  assert.throws(() => new DiBiDBClient({ baseUrl: "https://user:password@example.org" }), TypeError);
  assert.throws(() => new DiBiDBClient().getCollection(".."), TypeError);

  const server = createServer((request, response) => {
    response.writeHead(404, { "Content-Type": "application/json" }).end(JSON.stringify({ detail: "missing" }));
  });
  t.after(() => server.close());
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const client = new DiBiDBClient({ baseUrl: `http://127.0.0.1:${server.address().port}` });
  await assert.rejects(client.getCollection("missing"), { name: DiBiDBError.name, status: 404, detail: "missing" });
});
