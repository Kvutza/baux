"""Oceananigans.jl stratified Kelvin-Helmholtz PDE control (64x1x64)."""

from __future__ import annotations

import baux
from baux.config.candidates import RAASPDriver
from baux.experiment import restart_opts, surrogate_opts

OPT = (
    baux.enn(k=10, num_samples=5)
    | baux.ucb(beta=1.0)
    | baux.raasp(4096, num_candidates=4, driver=RAASPDriver.FAST)
    | baux.tr_bounds(length_init=0.8, length_min=0.5**11, length_max=1.6)
    | baux.regions(
        4,
        sharing="ellipsoid_ball",
        allocation="incumbent_ucb1",
        success_tolerance=2,
        failure_tolerance=3,
    )
    | surrogate_opts(fit_candidates=10)
    | restart_opts("maximin", 8)
)

STUDY = baux.study(
    tasks=[
        baux.task.oceananigans(
            "kelvin-helmholtz",
            grid=(64, 1, 64),
            actuators=2,
            steps=15,
            dt=0.02,
        )
    ],
    arms=[baux.arm("enn-r4", OPT, baseline=True)],
    rounds=250,
    reps=1,
)


if __name__ == "__main__":
    baux.run(STUDY)
