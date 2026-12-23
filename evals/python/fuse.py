"""FUSE.jl tokamak plant design and plasma control study (ARC & SPARC)."""

from __future__ import annotations

import baux
from baux.config.candidates import RAASPDriver
from baux.experiment import restart_opts, surrogate_opts

OPT = (
    baux.enn(k=10, num_samples=5)
    | baux.ucb(beta=1.0)
    | baux.raasp(64, num_candidates=4, driver=RAASPDriver.FAST)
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
        baux.task.fuse(
            "ARC",
            "whole-facility",
            objective="min_capital_cost",
            constraints=(
                "power_electric_net",
                "max_tf_coil_j",
                "max_oh_coil_j",
                "max_tf_coil_stress",
                "max_oh_coil_stress",
            ),
            penalty=50.0,
        ),
        baux.task.fuse(
            "SPARC",
            "dynamic-plasma",
            objective="max_fusion",
            constraints=("min_q95", "max_beta_normal"),
            penalty=25.0,
        ),
        baux.task.fuse(
            "SPARC",
            "pf-control",
            objective="max_q95",
            constraints=("min_q95",),
            penalty=25.0,
        ),
    ],
    arms=[baux.arm("enn-r4", OPT, baseline=True)],
    rounds=100,
    reps=1,
)


if __name__ == "__main__":
    baux.run(STUDY)
