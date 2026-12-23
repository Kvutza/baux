"""Manifolds, geometry-aware BO, pools, MORBO, lookahead, and portfolio tests."""

from __future__ import annotations

import baux
import numpy as np
import pytest


def test_manifolds():
    from evals.geometry.eval_manifolds import run_all_evals

    res = run_all_evals()
    hyp, st, cal, ch, vm = (
        res["hyperbolic_knn"],
        res["stiefel_stein"],
        res["wls_affine"],
        res["manifold_embeddings"],
        res["parallel_pmap"],
    )
    assert (
        hyp["rmse_conformal"] < hyp["rmse_euclidean"]
        and hyp["rmse_hyperbolic"] < hyp["rmse_euclidean"]
        and hyp["nll_conformal"] < hyp["nll_euclidean"]
        and hyp["nll_hyperbolic"] < hyp["nll_euclidean"]
    )
    assert (
        st["mse_stein"] < st["mse_raw"]
        and st["stiefel_err"] < 1e-12
        and cal["slope_err_wls"] < cal["slope_err_ols"]
        and cal["empirical_coverage"] >= cal["target_coverage"] - 0.025
    )
    assert (
        ch["s1_wrap_dist"] < 0.05 * ch["s1_opp_dist"]
        and ch["hellinger_err"] < 1e-14
        and ch["simplex_sum_err"] < 1e-14
        and ch["log_mid_err"] < 1e-14
        and ch["mahalanobis_match_rate"] == 1.0
    )
    assert (
        vm["digest_match_rate"] == 1.0
        and vm["unique_branch_ratio"] == 1.0
        and vm["steps_per_sec"] > 0.0
        and np.isfinite(vm["mean_best_y"])
    )
    sp = baux.Space(
        {"th": baux.Periodic(), "p": baux.Simplex(3), "lr": baux.Log(1e-4, 1.0)}
    )
    assert sp.tied_dims == ((0, 1), (2, 3, 4))


def _geospace():
    return baux.Space(
        {
            "opt": baux.Categorical(["adam", "muon", "sgd"]),
            "th": baux.Periodic(),
            "lr": baux.Log(1e-4, 1.0),
        }
    )


def _geocfgs():
    aff = baux.Affine([0.1], [1.2], [0.5])
    cfg_euc = baux.chain(
        baux.lhd(4),
        baux.raasp(4),
        baux.enn(k=3, num_samples=8, metric_learning="auto"),
        baux.ucb(),
    )
    cfg_hyp = baux.chain(
        baux.lhd(4),
        baux.raasp(4),
        baux.enn(
            k=3, num_samples=8, metric_learning="auto", geometry="hyperbolic", local_k=2
        ),
        baux.calibrate(aff),
        baux.ucb(),
    )
    return cfg_euc, cfg_hyp


def test_bogeometry():
    sp = _geospace()
    cfg_euc, cfg_hyp = _geocfgs()
    s_euc, s_hyp = baux.init(sp, cfg_euc), baux.init(sp, cfg_hyp)
    s_zero = baux.init(sp, baux.chain(baux.raasp(4), baux.zero()))
    assert isinstance(s_euc.config.surrogate, baux.ENNSurrogate)
    assert s_euc.config.surrogate.tied_dims == sp.tied_dims
    assert s_zero.config.candidates.tied_dims == sp.tied_dims
    s_conf = baux.with_geometry(s_euc, "conformal", local_k=2)
    assert isinstance(s_conf.config.surrogate, baux.ENNSurrogate)
    assert s_conf.config.surrogate.geometry == "conformal"

    s_euc, b_e = baux.ask(s_euc, 4)
    y_warm = -np.sum(b_e.points**2, axis=1)
    s_euc, mu_e = baux.tell(s_euc, b_e, y_warm)
    s_hyp, _ = baux.ask(s_hyp, 4)
    _, mu_h = baux.tell(s_hyp, b_e.points, y_warm)
    assert not np.allclose(mu_e, mu_h)
    assert s_euc.lengthscales is not None and s_euc.metric_weights is not None

    _, b3_e = baux.ask(s_euc, 2)
    assert b3_e.weights is not None
    assert isinstance(b3_e.params[0], dict)
    assert b3_e.params[0]["opt"] in ("adam", "muon", "sgd")
    assert isinstance(s_euc.best_params, dict)
    assert s_euc.best_params["opt"] in ("adam", "muon", "sgd")


def test_bogeoonline():
    sp = _geospace()
    cfg_online = baux.chain(
        baux.lhd(6),
        baux.enn(k=3, num_samples=6, metric_learning="auto"),
        baux.stein(rank=1),
        baux.calibrate(alpha=0.1),
        baux.thompson(),
    )
    s_on, b_on = baux.ask(baux.init(sp, cfg_online), 10)
    y_on = -10.0 * b_on.points[:, -1] ** 2 - 0.01 * np.sum(
        b_on.points[:, :-1] ** 2, axis=1
    )
    s_on2, mu_on = baux.tell(s_on, b_on, y_on)
    assert np.all(np.isfinite(mu_on))
    assert s_on2.metric_weights is not None
    assert s_on2.metric_weights[-1] > s_on2.metric_weights[0]


def test_largepools():
    bounds = np.tile([-2.0, 2.0], (16, 1))
    samplers = (
        (baux.raasp(6, num_candidates=32), 32),
        (baux.sobol(128), 128),
        (baux.uniform_pert(64), 64),
    )
    for pert_tf, pool_size in samplers:
        cfg = baux.chain(
            baux.lhd(4), pert_tf, baux.enn(k=4, num_samples=16), baux.ucb()
        )
        from baux.config.acquisition import UCBAcquisitionConfig

        assert isinstance(cfg.acquisition, UCBAcquisitionConfig)
        assert cfg.acquisition.beta == 1.0
        st = baux.init(bounds, cfg, key=baux.key(pool_size))
        st, warm = baux.ask(st, 4)
        st, _ = baux.tell(st, warm, -np.sum(warm.points**2, axis=1))
        st, batch = baux.ask(st, 4)
        assert batch.points.shape == (4, 16)
        assert st.telemetry.num_candidates == pool_size
        assert np.all((batch.points >= -2.0) & (batch.points <= 2.0))
        assert len({row.tobytes() for row in batch.points}) == 4
        st, _ = baux.tell(st, batch, -np.sum((batch.points - 0.5) ** 2, axis=1))
        assert st.num_observations == 8


def test_regionalpools():
    bounds = np.tile([-2.0, 2.0], (16, 1))
    reg_cfg = baux.chain(
        baux.lhd(4),
        baux.raasp(8, num_candidates=128),
        baux.enn(k=3, num_samples=12),
        baux.ucb(),
        baux.regions(3, sharing="box_contain", allocation="joint_acquisition"),
    )
    sr = baux.init(bounds, reg_cfg, key=baux.key(303))
    sr, w_batch = baux.ask(sr, 4)
    sr = baux.complete(sr, w_batch.ids, -np.sum(w_batch.points**2, axis=1))
    sr, m_batch = baux.ask(sr, 3)
    assert m_batch.points.shape == (3, 16) and sr.telemetry.num_candidates == 3 * 128
    sr = baux.complete(sr, m_batch.ids, -np.sum(m_batch.points**2, axis=1))
    assert sr.num_observations == 7 and sr.pending_ids is None


def test_morbomanifold():
    from dataclasses import replace as dc_replace

    from baux.config import (
        MorboTrustRegion,
        MultiObjectiveConfig,
        Rescalarize,
        RescalePolicy,
    )

    bounds = np.tile([-1.5, 1.5], (6, 1))
    base_cfg = baux.chain(
        baux.lhd(6),
        baux.sobol(64, num_pert=4),
        baux.enn(k=4, num_samples=12, scale_x=True),
        baux.thompson(),
    )
    for mode in (Rescalarize.ON_PROPOSE, Rescalarize.ON_RESTART):
        morbo_cfg = dc_replace(
            base_cfg,
            trust_region=MorboTrustRegion(
                multi_objective=MultiObjectiveConfig(num_metrics=2, alpha=0.05),
                rescale_policy=RescalePolicy(rescalarize=mode),
                noise_aware=True,
            ),
        )
        st = baux.init(bounds, morbo_cfg, key=baux.key(71))
        for _ in range(3):
            st, batch = baux.ask(st, 3)
            y = np.column_stack(
                [
                    -np.sum((batch.points - 0.3) ** 2, axis=1),
                    -np.sum((batch.points + 0.3) ** 2, axis=1),
                ]
            )
            st, _ = baux.tell(st, batch, y, y_var=np.full_like(y, 0.01))
        assert st.num_observations == 9 and st.y_obs.shape == (9, 2)


@pytest.mark.gp
def test_gpfork():
    gp_cfg = baux.chain(
        baux.lhd(4), baux.raasp(4, num_candidates=32), baux.gp(), baux.ucb()
    )
    gp_s0 = baux.init(np.tile([-1.0, 1.0], (3, 1)), gp_cfg, key=baux.key(55))
    gp_s1, gp_b1 = baux.ask(gp_s0, 4)
    gp_s2, _ = baux.tell(gp_s1, gp_b1, -np.sum(gp_b1.points**2, axis=1))
    gp_fork = gp_s2.fork(baux.key(56))
    gp_a, gp_ba = baux.ask(gp_s2, 2)
    gp_b, gp_bb = baux.ask(gp_fork, 2)
    assert gp_ba.points.shape == (2, 3) and gp_bb.points.shape == (2, 3)
    assert baux.digest(gp_a) != baux.digest(gp_b)


def test_cpuevals(tmp_path):
    from evals.python.eval_cpu import eval_fork, eval_sphere, eval_steady, eval_stream

    bounds = np.tile([-1.0, 1.0], (4, 1))
    disk_cfg = baux.chain(
        baux.raasp(4, num_candidates=32),
        baux.enn(
            k=3,
            num_samples=8,
            index="bpann_disk",
            storage="disk",
            work_dir=tmp_path / "disk_bo",
        ),
        baux.ucb(1.0),
    )
    s0 = baux.init(bounds, disk_cfg, seed=7)
    s1, b1 = baux.ask(s0, 4)
    y1 = -np.sum(b1.points**2, axis=1)
    s2, echoed = baux.tell(s1, b1, y1, return_mu=False)
    np.testing.assert_array_equal(echoed, y1)
    assert not echoed.flags.writeable and s2.num_observations == 4

    fork_res = eval_fork(quick=True, seed=0)
    steady_res = eval_steady(quick=True, seed=0)
    sphere_res = eval_sphere(quick=True, seed=0)
    stream_res = eval_stream(quick=True, seed=0)
    assert fork_res["unique_branch_ratio"] == 1.0
    assert steady_res["12d_50a_scalex_n600"]["shares_slabs"] is True
    assert sphere_res["wls_nrmse"] < sphere_res["raw_nrmse"]
    assert (
        stream_res["different_ranges_12d"]["bpann_disk_auto"][-1]["learned_metric"]
        is True
    )


@pytest.mark.slow
def test_cpubench():
    from evals.python.eval_cpu import run_cpu

    report = run_cpu(quick=True, seed=0)
    assert report["fork_50d"]["unique_branch_ratio"] == 1.0
    assert report["steady_cpu"]["12d_50a_scalex_n600"]["shares_slabs"] is True
    assert "ackley_8d" in report["regret_bo"]
    assert report["sphere_100d"]["wls_nrmse"] < report["sphere_100d"]["raw_nrmse"]
    assert (
        report["stream_12d"]["different_ranges_12d"]["bpann_disk_auto"][-1][
            "learned_metric"
        ]
        is True
    )


def test_lookahead():
    bounds = np.tile([-2.0, 2.0], (5, 1))
    with pytest.raises(ValueError):
        baux.lookahead(-0.1)
    with pytest.raises(ValueError):
        baux.lookahead(1.0, num_fantasies=0)
    with pytest.raises(ValueError):
        baux.lookahead(1.0, num_batches=0)

    pipe = baux.chain(
        baux.lhd(6),
        baux.raasp(5, num_candidates=96),
        baux.enn(k=4, num_samples=16),
        baux.lookahead(1.0, num_fantasies=3, num_batches=5),
    )
    st = baux.init(bounds, pipe, seed=19)

    def fn(x: np.ndarray) -> np.ndarray:
        return -np.sum((x - 0.3) ** 2, axis=1)

    st, _ = baux.step(st, fn, num_arms=6)
    st, _, traces = baux.scan(st, st.key, 4, fn, num_arms=3)
    assert len(traces) == 4 and st.num_observations == 18
    assert st.best_y is not None and np.isfinite(st.best_y)


def _portfolioarms():
    arm1 = baux.chain(
        baux.lhd(6),
        baux.raasp(6, num_candidates=96),
        baux.enn(k=4, num_samples=12, scale_x=True),
        baux.ucb(1.0),
    )
    arm2 = baux.chain(
        baux.lhd(6),
        baux.sobol(96, num_pert=4),
        baux.enn(k=4, num_samples=12, scale_x=True),
        baux.lookahead(1.0, num_fantasies=2, num_batches=4),
    )
    return arm1, arm2


def test_portfolio():
    bounds = np.tile([-2.0, 2.0], (6, 1))
    arm1, arm2 = _portfolioarms()
    ps = baux.init(
        bounds, baux.portfolio(arm1, arm2, exploration=0.8, share_data=True), seed=31
    )
    rng = np.random.default_rng(31)
    xw = rng.uniform(-2.0, 2.0, size=(280, 6))
    yw = -np.sum((xw - 0.2) ** 2, axis=1)
    ps, _ = baux.tell(ps, xw, yw, return_mu=False)
    assert ps.shares_slabs() is True

    def fn(x: np.ndarray) -> np.ndarray:
        return -np.sum((x - 0.2) ** 2, axis=1)

    ps, _, traces = baux.scan(ps, ps.key, 3, fn, num_arms=4)
    assert len(traces) == 3 and ps.num_observations == 292 and ps.shares_slabs() is True
    mu = baux.posterior_mu(ps, xw[:5])
    assert mu.shape in {(5, 1), (5,)}
    assert ps.fork(baux.key(77)).digest() != ps.digest()


def test_portfoliohet():
    bounds = np.tile([-2.0, 2.0], (6, 1))
    arm1, _ = _portfolioarms()
    het = baux.portfolio(
        arm1,
        baux.chain(
            baux.lhd(6),
            baux.raasp(6, num_candidates=64),
            baux.enn(k=4, num_samples=12, geometry="conformal"),
            baux.ucb(0.5),
        ),
        exploration=1.0,
        share_data=True,
    )

    def fn(x: np.ndarray) -> np.ndarray:
        return -np.sum((x - 0.2) ** 2, axis=1)

    hp = baux.init(bounds, het, seed=41)
    hp, _, _ = baux.scan(hp, hp.key, 3, fn, num_arms=4)
    assert hp.num_observations == 12
    hp, _ = baux.step(hp, fn, num_arms=8)
    assert hp.num_observations == 20
    assert hp.arms[0].num_observations == 20 and hp.arms[1].num_observations == 20
