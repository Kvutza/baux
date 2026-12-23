from __future__ import annotations

from dataclasses import replace

import baux
import numpy as np
import pytest
from baux import AskId
from baux.config import (
    NeighborIndex,
    RandomAcquisitionConfig,
    RegionalSearchPolicy,
    RestartCenterPolicy,
    UCBAcquisitionConfig,
    turbo_enn,
    turbo_one,
    turbo_zero,
)


def testidvalidation():
    with pytest.raises(TypeError, match="integer"):
        AskId(True)
    with pytest.raises(ValueError, match="unsigned 64-bit"):
        AskId(2**64)


def testpolicyencode():
    from baux.config.encode import encode

    defaults = RegionalSearchPolicy()
    assert defaults.allocation == "incumbent_ucb1"
    assert defaults.restart_memory == "fresh"
    assert defaults.controller == "turbo"

    config = replace(
        turbo_enn(num_init=1),
        trust_region=RegionalSearchPolicy(
            count=2,
            allocation="least_trials",
            restart_memory="retain_relevant",
            restart_center=RestartCenterPolicy(candidates=32, selection="maximin"),
            controller="fixed_radius",
            acquisitions=(None, UCBAcquisitionConfig(beta=1.25)),
        ),
    )
    encoded = encode(config)
    assert encoded is not None
    assert encoded["region_allocation"] == "least_trials"
    assert encoded["region_restart_memory"] == "retain_relevant"
    assert encoded["region_restart_candidates"] == 32
    assert encoded["region_restart_center_selection"] == "maximin"
    assert encoded["region_controller"] == "fixed_radius"
    assert encoded["region_acquisitions"] == [None, "ucb"]
    assert encoded["region_acquisition_betas"] == [None, 1.25]
    state = baux.init(domain=np.array([[0.0, 1.0]]), config=config, seed=83)
    assert state.num_regions == 2

    joint_config = replace(
        turbo_enn(num_init=1),
        trust_region=RegionalSearchPolicy(count=2, allocation="joint_acquisition"),
    )
    joint_state = baux.init(domain=np.array([[0.0, 1.0]]), config=joint_config, seed=85)
    _, batch = baux.ask(joint_state, 1)
    assert batch.points.shape == (1, 1)

    random_config = replace(
        turbo_zero(num_init=1),
        trust_region=RegionalSearchPolicy(
            count=2, acquisitions=(None, RandomAcquisitionConfig())
        ),
    )
    random_state = baux.init(
        domain=np.array([[0.0, 1.0]]), config=random_config, seed=84
    )
    _, batch2 = baux.ask(random_state, 2)
    assert batch2.points.shape == (2, 1)


def testbadpolicies():
    with pytest.raises(ValueError, match="allocation policy"):
        RegionalSearchPolicy(allocation="unknown")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="restart memory policy"):
        RegionalSearchPolicy(
            restart_memory="unknown"  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="regional controller"):
        RegionalSearchPolicy(controller="dynamic")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="match region count"):
        RegionalSearchPolicy(count=2, acquisitions=(None,))
    with pytest.raises(ValueError, match="beta"):
        RegionalSearchPolicy(
            acquisitions=(UCBAcquisitionConfig(beta=float("inf")),) * 4
        )


def test_badregionconfig():
    with pytest.raises(ValueError, match="count"):
        RegionalSearchPolicy(count=0)


@pytest.mark.parametrize(
    "sharing",
    ["box_contain", "ellipsoid_ball", "nearest_center", "origin_only"],
)
def test_diskregions(tmp_path, sharing):
    base = turbo_enn(num_init=2)
    cfg = replace(
        base,
        surrogate=replace(
            base.surrogate,
            k=2,
            index_driver=NeighborIndex.BPANN_DISK,
            enn_storage="disk",
            work_dir=tmp_path,
        ),
        trust_region=RegionalSearchPolicy(count=2, sharing=sharing),
    )
    state = baux.init(domain=np.array([[0.0, 1.0], [0.0, 1.0]]), config=cfg, seed=7)
    for _ in range(3):
        state, batch = baux.ask(state, 2)
        state, result = baux.tell(state, batch.points, -np.sum(batch.points**2, axis=1))
        assert np.all(np.isfinite(result))
    assert (tmp_path / "regions/slot-0-generation-0/num_obs.bin").exists()
    assert (tmp_path / "regions/slot-1-generation-0/num_obs.bin").exists()


def test_diskbranching(tmp_path):
    import gc

    base = turbo_enn(num_init=2)
    cfg = replace(
        base,
        surrogate=replace(
            base.surrogate,
            k=2,
            index_driver=NeighborIndex.BPANN_DISK,
            enn_storage="disk",
            work_dir=tmp_path,
        ),
        trust_region=RegionalSearchPolicy(count=2, sharing="ellipsoid_ball"),
    )
    s0 = baux.init(domain=np.array([[0.0, 1.0], [0.0, 1.0]]), config=cfg, seed=11)
    s1, batch = baux.ask(s0, 2)
    s2, _ = baux.tell(s1, batch.points, -np.sum(batch.points**2, axis=1))
    del s0, s1
    gc.collect()
    assert (tmp_path / "regions/slot-0-generation-0/num_obs.bin").exists()
    assert (tmp_path / "regions/slot-1-generation-0/num_obs.bin").exists()
    s3, b2 = baux.ask(s2, 2)
    s4, res = baux.tell(s3, b2.points, -np.sum(b2.points**2, axis=1))
    assert np.all(np.isfinite(res)) and s4.num_observations == 4


@pytest.mark.gp
def test_gpregions():
    pytest.importorskip("gpytorch")
    cfg = turbo_one(num_init=2, trust_region=RegionalSearchPolicy(count=2))
    state = baux.init(domain=np.array([[0.0, 1.0], [0.0, 1.0]]), config=cfg, seed=9)
    for _ in range(2):
        state, batch = baux.ask(state, 2)
        state, estimate = baux.tell(
            state, batch.points, -np.sum(batch.points**2, axis=1)
        )
        assert estimate.shape == (2,)
        assert np.all(np.isfinite(estimate))


def test_explicitimport():
    cfg = replace(turbo_zero(num_init=1), trust_region=RegionalSearchPolicy(count=2))
    state = baux.init(domain=np.array([[0.0, 1.0], [0.0, 1.0]]), config=cfg, seed=7)
    state, warmup = baux.ask(state, 1)
    state, _ = baux.tell(state, warmup.points, np.array([0.0]))
    state, _ = baux.import_observations(state, np.array([[0.5, 0.5]]), np.array([1.0]))
    state, pending = baux.ask(state, 2)
    state, _ = baux.import_observations(state, np.array([[0.6, 0.6]]), np.array([2.0]))
    state, _ = baux.tell(state, pending.points, np.array([3.0, 4.0]))
    assert state.num_observations == 5
    with pytest.raises(ValueError, match="explicit import"):
        baux.tell(state, pending.points, np.array([3.0, 4.0]))
    assert state.num_observations == 5


def test_001():
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    state = baux.init(domain=bounds, config=turbo_zero(), seed=0)
    state, batch = baux.ask(state, 4)
    x = batch.points
    y = -np.sum(x**2, axis=1)

    assert not x.flags.writeable
    assert y.flags.writeable

    state, mu = baux.tell(state, x, y)
    assert not x.flags.writeable
    assert not mu.flags.writeable
    with pytest.raises(ValueError):
        x[0, 0] = 999.0
    with pytest.raises(ValueError):
        mu[0] = 999.0
