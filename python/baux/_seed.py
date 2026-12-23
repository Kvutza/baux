"""Read-only array cloning, SplitMix64 seed folding, and device normalization."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, DTypeLike


class _HasSeed(Protocol):
    def seed(self) -> int: ...


type SeedLike = int | np.integer | bytes | bytearray | Generator | _HasSeed | object
type DeviceLike = str | object

_MASK64 = (1 << 64) - 1


def _foldseed(seed: int, salt: int) -> int:
    z = (int(seed) ^ ((int(salt) + 0x9E3779B97F4A7C15) & _MASK64)) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return int((z ^ (z >> 31)) & ((1 << 63) - 1))


def _resolveseed(
    seed: SeedLike | None = None,
    key: SeedLike | None = None,
    default_bytes: bytes | None = None,
) -> int:
    src: object = key if key is not None else seed
    if src is None:
        from . import _rust

        k = (
            _rust.Key()
            if default_bytes is None
            else _rust.Key.from_bytes(default_bytes)
        )
        return int(k.seed()) & ((1 << 63) - 1)
    if isinstance(src, (bytes, bytearray)):
        from . import _rust

        return int(_rust.Key.from_bytes(bytes(src)).seed()) & ((1 << 63) - 1)
    if isinstance(src, Generator):
        return int(src.integers(2**63 - 1))
    key_attr = getattr(src, "key", None)
    if key_attr is not None:
        src = key_attr
    seed_fn = getattr(src, "seed", None)
    if callable(seed_fn):
        return int(seed_fn()) & ((1 << 63) - 1)
    if isinstance(src, (int, np.integer)) and not isinstance(src, bool):
        return int(src) & ((1 << 63) - 1)
    raise TypeError(f"unsupported seed/key type: {type(src)!r}")


def _readonly(arr: ArrayLike, dtype: DTypeLike = float) -> np.ndarray:
    out = np.array(arr, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


def _normdev(device: DeviceLike) -> str:
    kind = device if isinstance(device, str) else getattr(device, "kind", None)
    if not isinstance(kind, str):
        raise TypeError(f"device must be a str or Device, got {type(device)!r}")
    name = kind.strip().lower() or "auto"
    if name not in ("cpu", "metal", "cuda", "auto"):
        raise ValueError(
            f"unsupported device {device!r}; expected 'cpu', 'metal', 'cuda', or 'auto'"
        )
    return name
