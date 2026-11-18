"""mHC-4 FineWeb slowrun pretraining experiment (Wasserstein single-state BO)."""

from __future__ import annotations

import baux
from baux.experiment import single_state, surrogate_opts

SPEC = baux.task.pretrain(
    model="mhc4",
    recipe="fineweb-slowrun-100m-v1",
    window=4096,
    rounds=128,
    target_ms=200,
    check_every=1,
    opt=(
        baux.enn(k=10, num_samples=10, geometry="wasserstein", local_k=8)
        | single_state()
        | baux.tr_bounds(length_init=0.004, length_min=0.001, length_max=0.032)
        | surrogate_opts(
            fit_candidates=30,
            epistemic_scale=0.1,
            aleatoric_scale=0.05,
            y_scale=0.005,
        )
    ),
)


if __name__ == "__main__":
    baux.run(SPEC)
