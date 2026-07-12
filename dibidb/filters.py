"""Metadata filtering."""

from __future__ import annotations

from typing import Any


def matches_filter(metadata: dict[str, Any], filt: dict[str, Any] | None) -> bool:
    if not filt:
        return True
    return _eval_filter(metadata, filt)


def _eval_filter(metadata: dict[str, Any], filt: dict[str, Any]) -> bool:
    if "$and" in filt:
        return all(_eval_filter(metadata, clause) for clause in filt["$and"])
    if "$or" in filt:
        return any(_eval_filter(metadata, clause) for clause in filt["$or"])
    if "$not" in filt:
        return not _eval_filter(metadata, filt["$not"])

    for key, condition in filt.items():
        if key.startswith("$"):
            raise ValueError(f"unsupported top-level operator: {key}")
        value = metadata.get(key)
        if isinstance(condition, dict):
            if not _eval_ops(value, condition):
                return False
        elif value != condition:
            return False
    return True


def _eval_ops(value: Any, ops: dict[str, Any]) -> bool:
    for op, expected in ops.items():
        if op == "$eq" and value != expected:
            return False
        if op == "$ne" and value == expected:
            return False
        if op == "$lt" and (value is None or value >= expected):
            return False
        if op == "$lte" and (value is None or value > expected):
            return False
        if op == "$gt" and (value is None or value <= expected):
            return False
        if op == "$gte" and (value is None or value < expected):
            return False
        if op == "$in" and value not in expected:
            return False
        if op == "$nin" and value in expected:
            return False
        if op == "$contains" and (not isinstance(value, (list, str)) or expected not in value):
            return False
        if op == "$exists":
            exists = value is not None
            if exists != expected:
                return False
        if op not in {"$eq", "$ne", "$lt", "$lte", "$gt", "$gte", "$in", "$nin", "$contains", "$exists"}:
            raise ValueError(f"unsupported operator: {op}")
    return True


def filter_ids(ids: list[str], metadata_map: dict[str, dict[str, Any]], filt: dict[str, Any] | None) -> list[str]:
    if not filt:
        return ids
    return [vid for vid in ids if matches_filter(metadata_map.get(vid, {}), filt)]


def estimate_selectivity(ids: list[str], metadata_map: dict[str, dict[str, Any]], filt: dict[str, Any] | None) -> float:
    if not filt or not ids:
        return 1.0
    return len(filter_ids(ids, metadata_map, filt)) / len(ids)
