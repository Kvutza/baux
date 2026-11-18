"""Tensor specification, resident buffers, and OpTree helpers for programs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn, cast

import numpy as np
import optree
import optree.dataclasses

if TYPE_CHECKING:
    from ..baux_rust import NativeBuffer


@dataclass(frozen=True)
class TensorSpec:
    """Shape and dtype of one tensor leaf; scalar tensors have shape ``()``."""

    shape: tuple[int, ...]
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if any(
            not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in self.shape
        ):
            raise ValueError("tensor dimensions must be nonnegative integers")
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.dtype == "bfloat16":
            import ml_dtypes

            dtype = np.dtype(ml_dtypes.bfloat16)
        else:
            dtype = np.dtype(self.dtype)
        object.__setattr__(self, "dtype", str(dtype))


def register[T: type](cls: T) -> T:
    """Register a dataclass; ``pytree_node=False`` field metadata is static.

    Reconstruction invokes the dataclass constructor. Classes with transforming
    constructors need an explicit OpTree registration in ``baux.program``.
    """
    return optree.dataclasses.register_node(cls, namespace="baux.program")


def _flatten(tree: object) -> tuple[list[object], optree.PyTreeSpec]:
    return optree.tree_flatten(
        cast("optree.PyTree[object]", tree), namespace="baux.program"
    )


def _spec(value: object) -> TensorSpec:
    if isinstance(value, TensorSpec):
        return value
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    if not isinstance(shape, Sequence) or dtype is None:
        raise TypeError(f"Expected TensorSpec or shaped array, got {type(value)!r}")
    return TensorSpec(tuple(shape), str(dtype))


def _check(values: Sequence[object], specs: tuple[TensorSpec, ...]) -> None:
    if len(values) != len(specs):
        raise ValueError(f"expected {len(specs)} tensors, got {len(values)}")
    for index, (value, spec) in enumerate(zip(values, specs, strict=True)):
        if _spec(value) != spec:
            raise ValueError(f"tensor {index}: expected {spec}, got {_spec(value)}")


@dataclass(frozen=True)
class Buffer:
    """A backend-owned tensor retaining its execution context."""

    _owner: object
    _value: NativeBuffer

    @property
    def shape(self) -> tuple[int, ...]:
        """Tensor dimensions without a host transfer."""
        return tuple(self._value.shape)

    @property
    def dtype(self) -> str:
        """Element dtype without a host transfer."""
        return str(self._value.dtype)

    def __array__(self, *args: object, **kwargs: object) -> NoReturn:
        del args, kwargs
        raise TypeError("resident buffers require executable.get() for host transfer")
