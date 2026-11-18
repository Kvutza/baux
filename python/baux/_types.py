"""Shared static typing aliases for arrays, JSON manifests, and pytree paths."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.intp]
type BoolArray = NDArray[np.bool_]
type JsonScalar = bool | int | float | str | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]
type JsonMapping = Mapping[str, JsonValue]
type PathKey = str | int

__all__ = [
    "ArrayLike",
    "BoolArray",
    "DTypeLike",
    "FloatArray",
    "IntArray",
    "JsonMapping",
    "JsonObject",
    "JsonScalar",
    "JsonValue",
    "PathKey",
]
