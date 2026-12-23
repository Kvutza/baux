"""One-million-token mHC-4 pretraining experiment (Metal, CUDA, or Modal)."""

from __future__ import annotations

import baux
from baux.experiment import gaussian, surrogate_opts

MHC4_1M = baux.task.pretrain(
    model="mhc4",
    recipe="stack-v3-rust-go-v1",
    window=1_048_576,
    rounds=1000,
    target_ms=1000,
    check_every=25,
    stage_samples=3,
    opt=(
        baux.enn(k=10, num_samples=10)
        | baux.thompson()
        | baux.tr_bounds(length_init=0.02, length_min=0.01, length_max=0.2)
        | gaussian(candidates=1, arms=1)
        | surrogate_opts(
            fit_candidates=30,
            epistemic_scale=0.05,
            aleatoric_scale=0.05,
            y_scale=1.0,
        )
    ),
)


if __name__ == "__main__":
    baux.run(MHC4_1M)
