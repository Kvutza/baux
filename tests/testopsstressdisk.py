"""Unit tests for synthetic stress data generators, checkpoints, and formatting."""

from __future__ import annotations

import re

import numpy as np
import pytest
from baux.surrogate import NeighborIndex
from ops.stress_disk import (
    DEFAULT_SHARD_MAX_ROWS,
    checkpoint_ns,
    format_header,
    format_row,
    iter_batches,
    iter_observations,
    make_observations,
    make_points,
    parse_driver2,
    rss_bytes,
    rss_bytes2,
    stress_width,
)

pytestmark = pytest.mark.slow


def _collectstream(
    *, num_obs: int, num_dim: int, seed: int, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for x_row, y_row in iter_observations(
        num_obs, num_dim=num_dim, seed=seed, batch_size=batch_size
    ):
        xs.append(x_row)
        ys.append(y_row)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def test_001():
    assert checkpoint_ns(100) == (1, 3, 10, 30, 100)
    assert checkpoint_ns(100_000)[-1] == 100_000
    assert checkpoint_ns(100_000)[:5] == (1, 3, 10, 30, 100)


def test_002():
    for max_n in (1, 3, 10, 30, 100, 1000, 10_000):
        ns = checkpoint_ns(max_n)
        assert ns[0] == 1 and ns[-1] <= max_n
        assert ns == tuple(sorted(ns)) and len(ns) == len(set(ns))


def test_003():
    for max_n in (30, 100, 1000):
        small = checkpoint_ns(max_n)
        large = checkpoint_ns(max_n * 2)
        assert small == large[: len(small)]


@pytest.mark.parametrize("name", ["flat", "bpann_disk"])
def test_parseindexdriver(name: str):
    driver = parse_driver2(name)
    assert isinstance(driver, NeighborIndex)


def test_004():
    q1 = make_points(1000, num_dim=4, seed=7)
    q2 = make_points(1000, num_dim=4, seed=7)
    assert q1.shape == (1000, 4)
    np.testing.assert_allclose(q1, q2)


def test_011():
    num_obs = 30
    stop_points = (1, 3, 10, 30)
    sizes = [
        x.shape[0]
        for x, _y in iter_batches(
            num_obs, num_dim=4, seed=0, batch_size=7, stop_points=stop_points
        )
    ]
    assert sum(sizes) == num_obs
    cumulative = np.cumsum(sizes)
    for stop in stop_points:
        assert stop in cumulative


def test_formatconfigheader():
    assert format_header(num_dim=10, num_obs=100) == "num_dim=10 num_obs=100"
    assert (
        format_header(num_dim=10, num_obs=100, work_dir="/tmp/enn_work")
        == "num_dim=10 num_obs=100 work_dir=/tmp/enn_work"
    )


def test_stressrownwidth():
    assert stress_width(10) == 2
    assert stress_width(100_000) == 6


def test_014():
    row = format_row(10, 1.2345, 0.0567, n_width=6)
    assert row == "    10 1.2345 0.0567"
    assert re.fullmatch(r" {4}10 1\.2345 0\.0567", row)
    row_large = format_row(100_000, 0.5, 12.3, n_width=6)
    assert row_large == "100000 0.5000 12.3000"


def test_016():
    x, y = make_observations(5, num_dim=3, seed=0)
    assert x.shape == (5, 3) and y.shape == (5, 1)


def test_017():
    num_obs, num_dim, seed = 250, 7, 0
    x_one, y_one = _collectstream(
        num_obs=num_obs, num_dim=num_dim, seed=seed, batch_size=1
    )
    x_hundred, y_hundred = _collectstream(
        num_obs=num_obs, num_dim=num_dim, seed=seed, batch_size=100
    )
    np.testing.assert_allclose(x_one, x_hundred)
    np.testing.assert_allclose(y_one, y_hundred)
    assert x_one.shape == (num_obs, num_dim) and y_one.shape == (num_obs, 1)


def test_018():
    num_obs, num_dim, seed = 250, 7, 0
    x_ref, y_ref = make_observations(num_obs, num_dim=num_dim, seed=seed)
    batches = list(
        iter_batches(num_obs, num_dim=num_dim, seed=seed, batch_size=num_obs)
    )
    assert len(batches) == 1
    x_batch, y_batch = batches[0]
    assert x_batch.shape == (num_obs, num_dim) and y_batch.shape == (num_obs, 1)
    np.testing.assert_allclose(x_batch, x_ref)
    np.testing.assert_allclose(y_batch, y_ref)


def test_019():
    num_obs, num_dim, seed = 37, 4, 3
    reference_x, reference_y = _collectstream(
        num_obs=num_obs, num_dim=num_dim, seed=seed, batch_size=17
    )
    for batch_size in (1, 7, 100):
        x_batch, y_batch = _collectstream(
            num_obs=num_obs, num_dim=num_dim, seed=seed, batch_size=batch_size
        )
        np.testing.assert_allclose(x_batch, reference_x)
        np.testing.assert_allclose(y_batch, reference_y)


@pytest.mark.parametrize("seed", [0, 1, 11])
def test_020(seed: int):
    rng = np.random.default_rng(seed)
    num_obs = int(rng.integers(1, 500))
    num_dim = int(rng.integers(1, 20))
    batch_a = int(rng.integers(1, 101))
    batch_b = int(rng.integers(1, 101))
    data_seed = int(rng.integers(0, 10_000))
    x_a, y_a = _collectstream(
        num_obs=num_obs, num_dim=num_dim, seed=data_seed, batch_size=batch_a
    )
    x_b, y_b = _collectstream(
        num_obs=num_obs, num_dim=num_dim, seed=data_seed, batch_size=batch_b
    )
    np.testing.assert_allclose(x_a, x_b)
    np.testing.assert_allclose(y_a, y_b)
    print(
        "iter_synthetic_observations_fuzz "
        f"seed={seed} num_obs={num_obs} num_dim={num_dim} "
        f"batch_a={batch_a} batch_b={batch_b}"
    )


@pytest.mark.parametrize("seed", [0, 1, 7, 42])
def test_checkpointnsfuzz(seed: int):
    rng = np.random.default_rng(seed)
    max_n = int(rng.integers(1, 50_000))
    ns = checkpoint_ns(max_n)
    assert ns[0] == 1 and all(1 <= n <= max_n for n in ns)
    assert ns == tuple(sorted(set(ns)))
    print(f"checkpoint_ns_fuzz seed={seed} max_n={max_n} len={len(ns)}")


def test_021():
    assert rss_bytes() > 0


def test_022():
    low_dim = rss_bytes2(num_dim=4, shard_max_rows=DEFAULT_SHARD_MAX_ROWS)
    high_dim = rss_bytes2(num_dim=40, shard_max_rows=DEFAULT_SHARD_MAX_ROWS)
    assert high_dim > low_dim
