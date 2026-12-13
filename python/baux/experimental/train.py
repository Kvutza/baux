"""Compatibility facade re-exporting the unified-IR `baux.train` FBIP API."""

from __future__ import annotations

from .. import train as _train
from ..train.cli import _cli, _cmd

__all__ = [*_train.__all__, "_cli", "_cmd"]


def __getattr__(name: str) -> object:
    if name in _train.__all__:
        return getattr(_train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


if __name__ == "__main__":
    raise SystemExit(_cli())
