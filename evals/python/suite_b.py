"""Suite B paired physics study: TokaGym plasma control and Oceananigans PDEs."""

from __future__ import annotations

import baux
from baux.experiment import ablate, gaussian, single_state

STUDY = baux.study(
    tasks=[
        baux.task.tokagym(),
        baux.task.oceananigans("kelvin-helmholtz", grid=(64, 1, 64), steps=15),
    ],
    arms=ablate(
        "random",
        baux.zero() | gaussian(candidates=4),
        enn_ucb=baux.enn(k=10, num_samples=10) | baux.ucb(beta=1.0),
        enn_thompson=baux.enn(k=10, num_samples=10) | baux.thompson(),
        enn_single_state=baux.enn(k=10, num_samples=10) | single_state(),
        enn_ucb_r4=(
            baux.enn(k=10, num_samples=10)
            | baux.ucb(beta=1.0)
            | baux.regions(4, sharing="ellipsoid_ball", allocation="incumbent_ucb1")
        ),
    ),
    rounds=500,
    reps=8,
    device="metal",
    rungs=[50, 200, 500],
)


if __name__ == "__main__":
    baux.run(STUDY)
