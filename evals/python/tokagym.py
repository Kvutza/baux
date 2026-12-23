"""TokaGym TCV plasma control paired study (independent, shared, PPO)."""

from __future__ import annotations

import baux
from baux.config.candidates import RAASPDriver
from baux.experiment import ppo, restart_opts, surrogate_opts

BASE = (
    baux.enn(k=10, num_samples=5)
    | baux.ucb(beta=1.0)
    | baux.raasp(13671, num_candidates=4, driver=RAASPDriver.FAST)
    | baux.tr_bounds(length_init=0.8, length_min=0.5**11, length_max=1.6)
    | surrogate_opts(fit_candidates=10)
    | restart_opts("maximin", 8)
)

STUDY = baux.study(
    tasks=[baux.task.tokagym()],
    arms=[
        baux.arm(
            "independent",
            BASE
            | baux.regions(
                10,
                sharing="origin_only",
                allocation="incumbent_ucb1",
                success_tolerance=2,
                failure_tolerance=3,
            ),
            baseline=True,
        ),
        baux.arm(
            "shared",
            BASE
            | baux.regions(
                10,
                sharing="ellipsoid_ball",
                allocation="incumbent_ucb1",
                success_tolerance=2,
                failure_tolerance=3,
            ),
        ),
        baux.arm("ppo", ppo()),
    ],
    rounds=10_000,
    reps=10,
)


if __name__ == "__main__":
    baux.run(STUDY)
