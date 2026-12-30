"""Metadata filter validation and matching."""

from __future__ import annotations

import operator
from typing import Any

_RANGES = {"$lt": operator.lt, "$lte": operator.le, "$gt": operator.gt, "$gte": operator.ge}
_FIELD_OPS = {"$eq", "$ne", "$in", "$nin", "$contains", "$exists", *_RANGES}


def validate_filter(filt: dict[str, Any], depth: int = 0) -> None:
    if not isinstance(filt, dict) or depth >= 32:
        raise ValueError("filters must be objects with fewer than 32 nested levels")
    for key, condition in filt.items():
        if not isinstance(key, str):
            raise ValueError("filter fields must be strings")
        if key in {"$and", "$or"}:
            if not isinstance(condition, list):
                raise ValueError(f"{key} requires an array of filters")
            for clause in condition:
                validate_filter(clause, depth + 1)
        elif key == "$not":
            validate_filter(condition, depth + 1)
        elif key.startswith("$"):
            raise ValueError(f"unsupported filter operator: {key}")
        elif isinstance(condition, dict):
            for op, expected in condition.items():
                if op not in _FIELD_OPS:
                    raise ValueError(f"unsupported filter operator: {op}")
                if op in {"$in", "$nin"} and not isinstance(expected, list):
                    raise ValueError(f"{op} requires an array")
                if op == "$exists" and not isinstance(expected, bool):
                    raise ValueError("$exists requires a boolean")
                if op in _RANGES and type(expected) not in (int, float, str):
                    raise ValueError(f"{op} requires a number or string")


def matches_filter(metadata: dict[str, Any], filt: dict[str, Any] | None) -> bool:
    if not filt:
        return True
    for key, condition in filt.items():
        if key == "$and":
            matched = all(matches_filter(metadata, clause) for clause in condition)
        elif key == "$or":
            matched = any(matches_filter(metadata, clause) for clause in condition)
        elif key == "$not":
            matched = not matches_filter(metadata, condition)
        elif isinstance(condition, dict):
            matched = _matches_field(metadata.get(key), key in metadata, condition)
        else:
            matched = metadata.get(key) == condition
        if not matched:
            return False
    return True


def _matches_field(value: Any, exists: bool, ops: dict[str, Any]) -> bool:
    for op, expected in ops.items():
        if op == "$exists" and exists != expected:
            return False
        if op == "$eq" and value != expected:
            return False
        if op == "$ne" and value == expected:
            return False
        if op == "$in" and value not in expected:
            return False
        if op == "$nin" and value in expected:
            return False
        if op == "$contains":
            if isinstance(value, str):
                if not isinstance(expected, str) or expected not in value:
                    return False
            elif not isinstance(value, list) or expected not in value:
                return False
        if op in _RANGES:
            comparable = (type(value) in (int, float) and type(expected) in (int, float)) or (
                isinstance(value, str) and isinstance(expected, str)
            )
            if not comparable or not _RANGES[op](value, expected):
                return False
    return True


def filter_ids(ids: list[str], metadata_map: dict[str, dict[str, Any]], filt: dict[str, Any] | None) -> list[str]:
    if not filt:
        return ids
    validate_filter(filt)
    return [vid for vid in ids if matches_filter(metadata_map.get(vid, {}), filt)]


def estimate_selectivity(ids: list[str], metadata_map: dict[str, dict[str, Any]], filt: dict[str, Any] | None) -> float:
    if not filt or not ids:
        return 1.0
    return len(filter_ids(ids, metadata_map, filt)) / len(ids)
