"""Shared input validation for the database and server."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

_COLLECTION_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", re.ASCII)
_WINDOWS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", re.IGNORECASE)


def validate_collection_name(name: str) -> str:
    if (
        not isinstance(name, str)
        or not _COLLECTION_NAME.fullmatch(name)
        or name.endswith(".")
        or _WINDOWS_DEVICE.fullmatch(name.split(".", 1)[0])
    ):
        raise ValueError("invalid collection name")
    return name


def vector_array(vector: Any, dimension: int) -> np.ndarray:
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.asarray(vector, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("vector must contain finite float32 values") from exc
    if array.shape != (dimension,):
        raise ValueError(f"expected a vector with dimension {dimension}")
    if not np.isfinite(array).all():
        raise ValueError("vector must contain finite float32 values")
    return array
