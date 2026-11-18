"""mHC-4 Slowrun GPT-2 (V=50,257) pure BO-EP pretraining experiment."""

from __future__ import annotations

import baux
from baux.experiment import boep

SPEC = baux.task.pretrain(
    model="mhc4",
    recipe="fineweb-slowrun-100m-v1",
    window=4096,
    rounds=2442,
    reps=3,
    check_every=64,
    device="metal",
    opt=boep(
        arch="mhc4",
        mode="newton-polar",
        lr=0.0025,
        lr_embed=0.008,
        ridge=0.05,
        decay=0.01,
        schedule="wsd",
    ),
)


if __name__ == "__main__":
    baux.run(SPEC)
