"""Recall evaluation for approximate indexes."""

from __future__ import annotations

import numpy as np

from dibidb.database import VectorDatabase
from dibidb.similarity import cosine_similarity_batch


def evaluate_recall(db: VectorDatabase, queries: np.ndarray, k: int = 10, gt_k: int | None = None) -> dict[str, float]:
    return evaluate_recall_with_ground_truth(db, queries, k=min(k, gt_k or k))


def evaluate_recall_with_ground_truth(db: VectorDatabase, queries: np.ndarray, k: int = 10) -> dict[str, float]:
    queries = np.asarray(queries, dtype=np.float32)
    if len(db.store) == 0:
        return {"recall_at_k": 0.0, "queries": 0.0, "k": float(k)}

    recalls: list[float] = []
    for query in queries:
        similarities = cosine_similarity_batch(query, db.store.vectors)
        top_indices = np.argsort(similarities)[::-1][:k]
        exact_ids = {db.store.ids[i] for i in top_indices}
        ann_ids = {r.id for r in db.search(query, k=k)}
        if exact_ids:
            recalls.append(len(exact_ids & ann_ids) / len(exact_ids))

    return {
        "recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "queries": float(len(queries)),
        "k": float(k),
        "index_type": db.config.index_type.value,
    }
