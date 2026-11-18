"""Paired multi-region synthetic benchmark study (replaces legacy Rust regional/)."""

from __future__ import annotations

import baux
import numpy as np
from baux.experiment import ablate


def _doublewell(x: np.ndarray) -> np.ndarray:
    a = np.sum((x - 1.5) ** 2, axis=-1)
    b = np.sum((x + 1.5) ** 2, axis=-1)
    return -np.minimum(a, b + 0.25)


def _rastrigin(x: np.ndarray) -> np.ndarray:
    d = x.shape[-1]
    return -(10.0 * d + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x), axis=-1))


def _ackley(x: np.ndarray) -> np.ndarray:
    sq = np.mean(x**2, axis=-1)
    cs = np.mean(np.cos(2.0 * np.pi * x), axis=-1)
    return 20.0 * np.exp(-0.2 * np.sqrt(sq)) + np.exp(cs) - 20.0 - np.e


ENN = baux.enn(k=10, num_samples=20) | baux.ucb(beta=1.0)

STUDY = baux.study(
    tasks=[
        baux.task.fn("double-well-8d", _doublewell, [[-3.0, 3.0]] * 8),
        baux.task.fn("rastrigin-8d", _rastrigin, [[-5.12, 5.12]] * 8),
        baux.task.fn("ackley-8d", _ackley, [[-5.0, 5.0]] * 8),
    ],
    arms=ablate(
        "random",
        baux.zero() | baux.lhd(num_init=8),
        enn_r1=ENN,
        enn_r4_box=ENN | baux.regions(4, sharing="box_contain"),
        enn_r4_ellipsoid=ENN | baux.regions(4, sharing="ellipsoid_ball"),
    ),
    rounds=40,
    reps=5,
    rungs=[15, 40],
)


if __name__ == "__main__":
    baux.run(STUDY)
