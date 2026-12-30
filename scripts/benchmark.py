"""Measure in-memory indexing, search latency and recall on seeded vectors."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from dibidb import IndexConfig, IndexType, VectorDatabase


def benchmark(index_type: IndexType, size: int, dimension: int) -> dict[str, float | int | str]:
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((size, dimension), dtype=np.float32)
    queries = vectors[rng.choice(size, 50, replace=False)]
    normalized = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    expected = [set(np.argsort(normalized @ query)[-10:].tolist()) for query in queries]
    config = IndexConfig(
        index_type=index_type, hnsw_ef_construction=80, ivf_nlist=64, ivf_nprobe=8, pq_nbits=6,
    )
    db = VectorDatabase("bench", dimension, config)
    started = perf_counter()
    db.insert_batch([{"id": str(i), "vector": vector} for i, vector in enumerate(vectors)])
    build_seconds = perf_counter() - started

    db.search(queries[0], k=10)
    latencies = []
    recalls = []
    for query, exact in zip(queries, expected):
        start = perf_counter()
        results = db.search(query, k=10)
        latencies.append((perf_counter() - start) * 1000)
        recalls.append(len({int(result.id) for result in results} & exact) / 10)
    return {
        "index": index_type.value,
        "vectors": size,
        "dimension": dimension,
        "batch_insert_seconds": round(build_seconds, 4),
        "search_ms_p50": round(float(np.median(latencies)), 4),
        "search_ms_p95": round(float(np.percentile(latencies, 95)), 4),
        "recall_at_10": round(float(np.mean(recalls)), 4),
    }


def main() -> None:
    rng = np.random.default_rng(9)
    vectors = rng.standard_normal((12_000, 64), dtype=np.float32)
    db = VectorDatabase("single", 64)
    started = perf_counter()
    for i, vector in enumerate(vectors):
        db.insert(str(i), vector)
    print(json.dumps({"single_inserts": len(vectors), "seconds": round(perf_counter() - started, 4)}), flush=True)

    for index_type, size, dimension in [
        (IndexType.FLAT, 40_000, 128),
        (IndexType.HNSW, 1200, 64),
        (IndexType.IVF, 8000, 64),
        (IndexType.IVF_PQ, 4000, 64),
    ]:
        print(json.dumps(benchmark(index_type, size, dimension)), flush=True)


if __name__ == "__main__":
    main()
