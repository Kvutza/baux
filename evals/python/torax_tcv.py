"""TORAX 2.0.0 TCV plasma control paired study (independent, shared, PPO)."""

from __future__ import annotations

import baux
from baux.experiment import ppo, restart_opts

BASE = (
    baux.zero()
    | baux.raasp(16053, num_candidates=2)
    | baux.tr_bounds(length_init=0.8, length_min=0.5**11, length_max=1.6)
    | restart_opts("maximin", 8)
)

STUDY = baux.study(
    tasks=[baux.task.torax()],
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
