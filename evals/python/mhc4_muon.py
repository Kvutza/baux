"""Exact Backprop + Muon baseline on 265.6M mHC-4 (FineWeb slowrun)."""

from __future__ import annotations

import baux
from baux.experiment import muon

SPEC = baux.task.pretrain(
    model="mhc4",
    recipe="fineweb-slowrun-100m-v1",
    window=4096,
    rounds=128,
    target_ms=200,
    check_every=1,
    opt=muon(),
)


if __name__ == "__main__":
    baux.run(SPEC)
