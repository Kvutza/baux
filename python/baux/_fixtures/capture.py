"""Golden trajectory capture utilities for TuRBO optimizer regression tests."""

from __future__ import annotations

from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np

from baux.config import OptimizerConfig

from .catalog import (
    FIXTURE_OBJECTIVES,
    PREFIX_CONFIG,
    FixtureGeneratorEntry,
    FixtureRunSpec,
    subdir_entry,
)

UPSTREAM_ENN_REVISION = "f8f6a5dada9e85d1a196b7281be4b1b070e0a3ef"
RNG_SEMANTICS = "BAUX pure functional Key/Prng split stream"


class FixtureStep(TypedDict):
    """Serialized ask/tell record for one optimizer cycle."""

    ask: list[list[float]]
    tell_y: list[list[float]]
    tr_length: float
    tr_count: int
    tell_y_var: NotRequired[list[list[float]] | list[float]]
    y_var: NotRequired[list[list[float]] | list[float]]


class FixtureData(TypedDict):
    """Serialized golden optimizer trajectory fixture payload."""

    upstream_enn_revision: str
    rng_semantics: str
    seed: int
    num_cycles: int
    num_arms: int
    objective: str
    bounds: list[list[float]]
    steps: list[FixtureStep]


def capture_optimizer(
    bounds: np.ndarray,
    config: OptimizerConfig,
    seed: int,
    run: FixtureRunSpec,
) -> FixtureData:
    """Run an optimizer for `run.num_cycles` steps and record its trajectory."""
    from baux.state import _makeinner

    objective_fn = FIXTURE_OBJECTIVES[run.objective]
    rng = np.random.default_rng(seed)
    opt = _makeinner(bounds, config, int(rng.integers(2**63 - 1)))
    steps: list[FixtureStep] = []
    for _ in range(run.num_cycles):
        opt, x = opt.ask(run.num_arms)
        y = objective_fn(x)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        opt = opt.tell(x, y)
        steps.append(
            {
                "ask": x.tolist(),
                "tell_y": y.tolist(),
                "tr_length": float(opt.tr_length()),
                "tr_count": int(opt.num_observations()),
            }
        )
    return {
        "upstream_enn_revision": UPSTREAM_ENN_REVISION,
        "rng_semantics": RNG_SEMANTICS,
        "seed": seed,
        "num_cycles": run.num_cycles,
        "num_arms": run.num_arms,
        "objective": run.objective,
        "bounds": bounds.tolist(),
        "steps": steps,
    }


def build_fixture(entry: FixtureGeneratorEntry, seed: int) -> FixtureData:
    """Build a golden fixture payload for a catalog entry and random seed."""
    config = PREFIX_CONFIG[entry.config_key]
    return capture_optimizer(entry.bounds, config, seed, entry.run)


def output_path(entry: FixtureGeneratorEntry, seed: int, root: Path) -> Path:
    """Resolve the output TOML file path for a fixture entry and seed."""
    subdir = subdir_entry(entry)
    return root / "tests" / "fixtures" / subdir / f"{entry.prefix}{seed}.toml"
