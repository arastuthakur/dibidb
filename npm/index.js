const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"]);

function segment(value) {
  if (typeof value !== "string" || !value || value === "." || value === ".." || /[/\\]/u.test(value)) {
    throw new TypeError("Expected a nonempty ID without slashes or dot segments");
  }
  return encodeURIComponent(value);
}

function collectionPath(name) {
  return `/collections/${segment(name)}`;
}

export class DiBiDBError extends Error {
  constructor(status, detail) {
    super(typeof detail === "string" ? detail : `DiBiDB returned HTTP ${status}`);
    this.name = "DiBiDBError";
    this.status = status;
    this.detail = detail;
  }
}

export class DiBiDBClient {
  #baseUrl;
  #apiKey;
  #timeoutMs;

  constructor({ baseUrl = "http://127.0.0.1:8000", apiKey, timeoutMs = 30_000 } = {}) {
    const url = new URL(baseUrl);
    if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
      throw new TypeError("baseUrl must be an HTTP(S) URL without credentials, a query, or a fragment");
    }
    if (apiKey !== undefined && (typeof apiKey !== "string" || !/^[!-~]{32,}$/u.test(apiKey))) {
      throw new TypeError("apiKey must contain at least 32 printable ASCII characters without spaces");
    }
    if (apiKey && url.protocol === "http:" && !LOOPBACK_HOSTS.has(url.hostname)) {
      throw new TypeError("An API key requires HTTPS for remote servers");
    }
    if (!Number.isInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 2_147_483_647) {
      throw new TypeError("timeoutMs must be a positive 32-bit integer");
    }
    this.#baseUrl = url.href.replace(/\/+$/u, "");
    this.#apiKey = apiKey;
    this.#timeoutMs = timeoutMs;
  }

  async #request(method, path, body) {
    const headers = { Accept: "application/json" };
    if (this.#apiKey) headers.Authorization = `Bearer ${this.#apiKey}`;
    if (body !== undefined) headers["Content-Type"] = "application/json";
    const response = await fetch(this.#baseUrl + path, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      redirect: "error",
      signal: AbortSignal.timeout(this.#timeoutMs),
    });
    if (!response.ok) {
      let detail;
      if (response.headers.get("content-type")?.includes("application/json")) {
        try {
          detail = (await response.json())?.detail;
        } catch (error) {
          if (!(error instanceof SyntaxError)) throw error;
        }
      } else {
        await response.body?.cancel();
      }
      throw new DiBiDBError(response.status, detail);
    }
    return response.status === 204 ? undefined : response.json();
  }

  health() {
    return this.#request("GET", "/health");
  }

  listCollections() {
    return this.#request("GET", "/collections");
  }

  createCollection(options) {
    return this.#request("POST", "/collections", options);
  }

  getCollection(name) {
    return this.#request("GET", collectionPath(name));
  }

  deleteCollection(name) {
    return this.#request("DELETE", collectionPath(name));
  }

  reindex(name, options) {
    return this.#request("POST", `${collectionPath(name)}/reindex`, options);
  }

  upsert(name, vector) {
    return this.#request("POST", `${collectionPath(name)}/vectors`, vector);
  }

  upsertBatch(name, vectors, { retrain = true } = {}) {
    return this.#request("POST", `${collectionPath(name)}/vectors/batch`, { vectors, retrain });
  }

  listVectors(name, { offset = 0, limit = 100 } = {}) {
    const query = new URLSearchParams({ offset, limit });
    return this.#request("GET", `${collectionPath(name)}/vectors?${query}`);
  }

  getVector(name, id) {
    return this.#request("GET", `${collectionPath(name)}/vectors/${segment(id)}`);
  }

  deleteVector(name, id) {
    return this.#request("DELETE", `${collectionPath(name)}/vectors/${segment(id)}`);
  }

  search(name, options) {
    return this.#request("POST", `${collectionPath(name)}/search`, options);
  }

  evaluateRecall(name, options) {
    return this.#request("POST", `${collectionPath(name)}/recall`, options);
  }

  saveCollection(name) {
    return this.#request("POST", `${collectionPath(name)}/save`);
  }

  loadCollection(name) {
    return this.#request("POST", `${collectionPath(name)}/load`);
  }
}
