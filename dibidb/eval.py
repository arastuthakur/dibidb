"""Recall evaluation for approximate indexes."""

from __future__ import annotations

import numpy as np

from dibidb.database import VectorDatabase
from dibidb.similarity import normalize, top_indices
from dibidb.validation import vector_array


def evaluate_recall(db: VectorDatabase, queries: np.ndarray, k: int = 10, gt_k: int | None = None) -> dict[str, float | str]:
    return evaluate_recall_with_ground_truth(db, queries, k=min(k, gt_k or k))


def evaluate_recall_with_ground_truth(db: VectorDatabase, queries: np.ndarray, k: int = 10) -> dict[str, float | str]:
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    recalls: list[float] = []
    for query in queries:
        query = vector_array(query, db.store.dimension)
        similarities = db.store.vectors @ normalize(query)
        exact_ids = {db.store.id_at(i) for i in top_indices(similarities, k)}
        ann_ids = {r.id for r in db.search(query, k=k)}
        if exact_ids:
            recalls.append(len(exact_ids & ann_ids) / len(exact_ids))

    return {
        "recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "queries": float(len(queries)),
        "k": float(k),
        "index_type": db.config.index_type.value,
    }
