"""Tests for the functional Python frontend API (PyTrees, combinators, pure state)."""

from __future__ import annotations

from dataclasses import dataclass

import baux
import numpy as np
import pytest
from baux.pytree import (
    categorical,
    mlp_forward,
    mlp_spec,
    unflatten_batch,
    unflatten_stacked,
)


@dataclass(frozen=True)
class LayerBlock:
    weight: np.ndarray
    bias: np.ndarray


def test_pytreespec():
    template = {
        "encoder": LayerBlock(
            weight=np.zeros((4, 3)),
            bias=np.zeros((4,)),
        ),
        "head": (2, 4),
    }
    spec = baux.pytree_bounds(template, low=-2.0, high=2.0)
    assert spec.dim == 4 * 3 + 4 + 2 * 4
    assert spec.bounds.shape == (24, 2)
    assert not spec.bounds.flags.writeable

    flat = np.arange(24, dtype=float)
    tree = baux.unflatten(flat, spec)
    assert isinstance(tree["encoder"], LayerBlock)
    assert tree["encoder"].weight.shape == (4, 3)
    assert tree["encoder"].bias.shape == (4,)
    assert tree["head"].shape == (2, 4)
    np.testing.assert_allclose(baux.ravel(tree, spec), flat)

    batch_flat = np.vstack([flat, flat + 10.0])
    trees = unflatten_batch(batch_flat, spec)
    assert len(trees) == 2
    np.testing.assert_allclose(baux.ravel(trees, spec), batch_flat)

    stacked = unflatten_stacked(batch_flat, spec)
    assert stacked["encoder"].weight.shape == (2, 4, 3)
    assert stacked["head"].shape == (2, 2, 4)
    np.testing.assert_allclose(baux.ravel(stacked, spec), batch_flat)


def test_mlpspec():
    spec = mlp_spec([(8, 4), (2, 8)], low=-0.5, high=0.5)
    assert spec.dim == (8 * 4 + 8) + (2 * 8 + 2)
    flat = np.full(spec.dim, 0.1, dtype=float)
    params = spec.unflatten(flat)
    obs = np.ones(4, dtype=float)
    out = mlp_forward(params, obs, act=np.tanh)
    assert out.shape == (2,)
    assert np.all(np.isfinite(out))


def test_combinators():
    cfg1 = baux.chain(
        baux.lhd(6),
        baux.raasp(12, num_candidates=64),
        baux.enn(k=5, num_samples=32),
        baux.ucb(beta=1.0),
        baux.tr_bounds(length_init=0.6, length_min=0.05, length_max=1.2),
        baux.regions(3, sharing="ellipsoid_ball", allocation="least_trials"),
    )
    pipe = (
        baux.lhd(6)
        | baux.raasp(12, num_candidates=64)
        | baux.enn(k=5, num_samples=32)
        | baux.ucb(beta=1.0)
        | baux.tr_bounds(length_init=0.6, length_min=0.05, length_max=1.2)
        | baux.regions(3, sharing="ellipsoid_ball", allocation="least_trials")
    )
    cfg2 = pipe()
    assert cfg1 == cfg2
    assert cfg1.init.num_init == 6
    assert cfg1.candidates.num_pert == 12
    assert cfg1.trust_region.count == 3
    assert cfg1.trust_region.sharing == "ellipsoid_ball"

    cfg_zero = baux.chain(baux.sobol(32), baux.zero(), baux.random_acq())
    assert cfg_zero.candidates.num_candidates == 32

    cfg_pareto = baux.chain(
        baux.uniform_pert(32), baux.enn(k=8, num_samples=None), baux.pareto()
    )
    assert cfg_pareto.surrogate.k == 8

    cfg_th = baux.chain(baux.lhd(4), baux.gp(), baux.thompson())
    assert cfg_th.init.num_init == 4


def test_purebranching():
    spec = mlp_spec([(4, 2), (1, 4)], low=-1.0, high=1.0)
    cfg = baux.chain(
        baux.lhd(4), baux.raasp(4), baux.enn(k=3, num_samples=16), baux.ucb()
    )
    s0 = baux.init(spec, cfg)
    assert s0.digest() == baux.init(spec, cfg).digest()
    assert s0.num_observations == 0 and not hasattr(s0, "region_count")

    s1, b1 = baux.ask(s0, 4)
    _s1_dup, b1_dup = baux.ask(s0, 4)
    np.testing.assert_array_equal(b1.points, b1_dup.points)
    assert len(b1.params) == 4
    assert b1.stacked[0]["weight"].shape == (4, 4, 2)

    y_a = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    y_b = np.array([40.0, 30.0, 20.0, 10.0], dtype=float)
    x_caller = b1.points.copy()
    assert x_caller.flags.writeable
    assert y_a.flags.writeable

    s2_a, mu_a = baux.tell(s1, x_caller, y_a)
    s2_b, mu_b = baux.tell(s1, b1.stacked, y_b)

    assert x_caller.flags.writeable
    assert y_a.flags.writeable
    assert s0.num_observations == 0
    assert s1.num_observations == 0
    assert s2_a.num_observations == 4
    assert s2_b.num_observations == 4
    assert not np.allclose(mu_a, mu_b)
    assert s2_a.best_params is not None

    pred_a = baux.posterior_mu(s2_a, b1.params)
    pred_b = baux.posterior_mu(s2_b, b1.stacked)
    assert not np.allclose(pred_a, pred_b)


def test_multiregionpure():
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
    cfg = baux.chain(
        baux.lhd(2),
        baux.zero(),
        baux.regions(2, sharing="ellipsoid_ball"),
    )
    s0 = baux.init(bounds, cfg)
    s1, warm = baux.ask(s0, 2)
    s2 = baux.complete(s1, warm, np.array([0.5, 1.5]))
    assert s2.pending_ids is None
    assert s2.num_observations == 2

    s3, reg_batch = baux.ask(s2, 2)
    s3_branch = baux.cancel(s3, [reg_batch.ids[0]])
    s3_done = baux.complete(s3_branch, [reg_batch.ids[1]], np.array([2.5]))
    assert s3_done.pending_ids is None
    assert s3.pending_ids is not None

    s4, abandoned = baux.restart_region(s3, 0, np.zeros(3))
    assert isinstance(abandoned, tuple)
    s5, _ = baux.import_observations(s4, np.zeros((1, 3)), np.array([3.0]))
    assert s5.num_observations == 3


def test_stepscan():
    bounds = np.array([[-2.0, 2.0], [-2.0, 2.0]])
    cfg = baux.chain(baux.lhd(2), baux.zero())
    s0 = baux.init(bounds, cfg)

    s_scan, next_key, traces = baux.scan(
        s0, baux.key(0), 5, lambda pts: -np.sum(pts**2, axis=-1), num_arms=2
    )
    assert len(traces) == 5
    assert s_scan.num_observations == 10
    assert s0.num_observations == 0
    assert next_key != baux.key(0)
    assert traces[-1]["step"] == 4 and traces[-1]["digest"] == s_scan.digest()
    assert traces[-1]["best_y"] == s_scan.best_y


def test_pmap():
    cfg = baux.chain(baux.sobol(4), baux.enn(k=3, num_samples=8), baux.ucb())
    root = baux.init([[-2.0, 2.0], [-2.0, 2.0]], cfg)

    def run_branch(idx: int, st: baux.OptimizerState, bk: baux.Key):
        shift = 0.25 * float(idx)
        fin, nk, tr = baux.scan(
            st, bk, 3, lambda _, x: -np.sum((x - shift) ** 2, axis=1), num_arms=2
        )
        return fin.digest(), nk, tr[-1]["best_y"]

    out_a = baux.pmap(root, root.key, 4, run_branch)
    out_b = baux.pmap(root, root.key, 4, run_branch)
    assert out_a == out_b and len({d for d, _, _ in out_a}) == 4


def test_functionalenn():
    sp = baux.Space({"x": (3,)}, low=-1.0, high=1.0)
    rng = np.random.default_rng(sp.key.seed())
    x0 = rng.uniform(-1.0, 1.0, size=(8, 3))
    y0 = np.sum(x0**2, axis=1)
    st0 = baux.enn_init(x0, y0, scale_x=True)
    assert x0.flags.writeable
    assert y0.flags.writeable
    assert len(st0) == 8

    x1 = rng.uniform(-1.0, 1.0, size=(4, 3))
    y1 = np.sum(x1**2, axis=1)
    st1 = baux.append(st0, x1, y1)
    assert len(st0) == 8
    assert len(st1) == 12

    xq = rng.uniform(-1.0, 1.0, size=(4, 3))
    params = baux.fit(st1, k=4, num_samples=16)
    post = baux.posterior(st1, xq, params)
    assert post.mu.shape == (4, 1)
    st_hyp = baux.with_geometry(st1, "hyperbolic", local_k=3)
    post_hyp = baux.posterior(st_hyp, xq, params)
    assert post_hyp.mu.shape == (4, 1) and not np.allclose(post.mu, post_hyp.mu)
    draws, idx = baux.sample(st1, xq, params, num_draws=3)
    assert draws.shape == (4, 1, 3)
    assert idx.shape[0] == 4


def test_noquantization():
    import baux.experimental as exp

    for name in (
        "quantize_int4",
        "quantize_e2m1",
        "weight_int4_select_ucb",
        "set_path",
    ):
        assert not hasattr(baux, name)
        assert not hasattr(exp, name)
        with pytest.raises(AttributeError):
            getattr(baux, name)


def test_key():
    sp_a = baux.Space({"x": (2,)}, low=-1.0, high=1.0)
    sp_b = baux.Space({"x": (3,)}, low=-1.0, high=1.0)
    k0 = baux.key(sp_a)
    assert k0 == sp_a.key and k0 != sp_b.key
    assert baux.key() != baux.key()
    assert repr(k0).startswith("Key(0x")
    a1, b1 = baux.split(k0)
    assert (a1, b1) == baux.split(k0) and a1 != b1
    quad = baux.split(k0, 4)
    assert len(quad) == 4 and quad == baux.split(k0, 4)
    assert baux.fold(k0, 7) == baux.fold(k0, 7) != baux.fold(k0, 8)
    assert baux.Key.from_pair(k0.hi, k0.lo) == k0


def test_categorical():
    cat = categorical(["adam", "muon", "sgd"], separation=3.0)
    spec = baux.pytree_bounds(
        {"lr": 0.01, "opt": cat, "w": np.zeros(2)}, low=-1.0, high=1.0
    )
    assert spec.dim == 6 and spec.tied_dims == ((1, 2, 3),)
    vec = baux.ravel({"lr": 0.5, "opt": "muon", "w": np.array([0.2, -0.3])}, spec)
    assert np.allclose(vec[1:4], [0.0, 1.0, 0.0])
    restored = baux.unflatten(vec, spec)
    assert restored["opt"] == "muon" and np.allclose(restored["w"], [0.2, -0.3])


def test_stiefel():
    raw_l = np.array([[1.0], [0.9], [-0.8]])
    rng = np.random.default_rng(baux.key(raw_l).seed())
    x = rng.uniform(-1.0, 1.0, size=(12, 3))
    y = np.column_stack([x[:, 0], x[:, 0] + 0.1 * x[:, 1], -x[:, 0]])
    st = baux.Stiefel.from_cov(y, rank=1)
    aff = baux.Affine(np.zeros(3), np.array([1.2, 1.0, 0.8]), np.array([0.5, 0.5, 0.5]))
    s_plain = baux.enn_init(x, y)
    s_mod = baux.calibrate(baux.stein(s_plain, st), aff)
    s_auto = baux.calibrate(baux.stein(s_plain, rank=1), alpha=0.1)
    p = baux.ENNParams(k_neighbors=4, epistemic_scale=1.0, aleatoric_scale=0.1)
    xq = np.array([[0.1, -0.2, 0.3], [-0.4, 0.2, -0.1]])
    out_plain = baux.posterior(s_plain, xq, p)
    out_mod = baux.posterior(s_mod, xq, p)
    out_auto = baux.posterior(s_auto, xq, p)
    d_plain, _ = baux.sample(s_plain, xq, p, seeds=[7, 8])
    d_mod, _ = baux.sample(s_mod, xq, p, seeds=[7, 8])
    assert not np.allclose(out_plain.mu, out_mod.mu)
    assert not np.allclose(out_plain.mu, out_auto.mu)
    assert not np.allclose(d_plain, d_mod)


def test_fork():
    cfg = baux.chain(baux.sobol(4), baux.enn(k=3), baux.ucb())
    s0 = baux.init([[-1.0, 1.0], [-1.0, 1.0]], cfg)
    s1, b1 = baux.ask(s0, 4)
    s2, _ = baux.tell(s1, b1, -np.sum(b1.points**2, axis=1))
    branch_a, ba = baux.ask(s2, 2)
    branch_b, bb = baux.ask(s2, 2)
    assert np.allclose(ba.points, bb.points) and baux.digest(branch_a) == baux.digest(
        branch_b
    )
    sa_done, _ = baux.tell(branch_a, ba, -np.sum(ba.points**2, axis=1))
    sb_done, _ = baux.tell(branch_b, bb, -np.sum(bb.points**2, axis=1) - 10.0)
    assert baux.digest(sa_done) != baux.digest(sb_done) and s2.num_observations == 4


def test_freeze():
    cfg = baux.chain(
        baux.lhd(8),
        baux.sobol(64),
        baux.enn(k=5, scale_x=True),
        baux.ucb(),
    )
    bounds = np.tile([-3.0, 3.0], (40, 1))
    s0 = baux.init(bounds, cfg, key=baux.key(42))

    s = s0
    for step in range(10):
        s, batch = baux.ask(s, 8)
        norm = np.sum(batch.points**2, axis=1)
        y = (100.0 - 1e-3 * norm) if step == 0 else (-50.0 * float(step) - 1e-3 * norm)
        yvar = 0.01 + 0.002 * np.arange(8, dtype=float)
        s, _ = baux.tell(s, batch, y, y_var=yvar)

    assert s.num_observations == 80
    assert s.epoch == 20
    assert abs(s.tr_length - 0.4) < 1e-12

    blob = baux.freeze(s)
    s_restored = baux.thaw(s0, blob)
    assert s_restored.num_observations == 80
    assert s_restored.epoch == s.epoch == 20
    assert s_restored.seed == s.seed
    assert s_restored.tr_length == s.tr_length
    assert baux.digest(s_restored) == baux.digest(s)
    assert baux.freeze(s_restored) == blob
    assert np.array_equal(s_restored.x_obs, s.x_obs)
    assert np.array_equal(s_restored.y_obs, s.y_obs)

    xq = np.linspace(-1.0, 1.0, 80).reshape(2, 40)
    assert np.array_equal(baux.posterior_mu(s_restored, xq), baux.posterior_mu(s, xq))

    s_after_live = s
    s_after_rest = s_restored
    for _ in range(2):
        s_next_live, b_live = baux.ask(s_after_live, 8)
        s_next_rest, b_rest = baux.ask(s_after_rest, 8)
        assert np.array_equal(b_live.points, b_rest.points)
        assert b_live.ids == b_rest.ids
        assert baux.digest(s_next_live) == baux.digest(s_next_rest)
        y_fail = -500.0 - np.sum(b_live.points**2, axis=1)
        yv_fail = 0.02 + 0.001 * np.arange(8, dtype=float)
        s_after_live, _ = baux.tell(s_next_live, b_live, y_fail, y_var=yv_fail)
        s_after_rest, _ = baux.tell(s_next_rest, b_rest, y_fail, y_var=yv_fail)
        assert s_after_rest.tr_length == s_after_live.tr_length
        assert baux.digest(s_after_rest) == baux.digest(s_after_live)
    assert abs(s_after_rest.tr_length - 0.2) < 1e-12

    # Verify y_var requirement is preserved on restored state
    with pytest.raises(ValueError, match="y_var"):
        baux.tell(s_restored, b_rest, y_fail)

    # Forked seed + scan/pmap rollout commutativity
    s_clean, _, _ = baux.scan(
        s0,
        baux.key(19),
        6,
        eval_fn=lambda x: -np.sum((x - 0.25) ** 2, axis=1),
        num_arms=4,
    )
    s_fork = s_clean.fork(baux.key(777))
    assert baux.digest(s_fork) != baux.digest(s_clean)
    s_fork_rest = baux.thaw(s0, baux.freeze(s_fork))
    assert baux.digest(s_fork_rest) == baux.digest(s_fork)

    def fn(x):
        return -np.sum((x - 0.25) ** 2, axis=1)

    roll_live = baux.pmap(
        s_fork,
        baux.key(99),
        branches=4,
        branch_fn=lambda i, st, k: baux.digest(
            baux.scan(st, k, 3, eval_fn=fn, num_arms=2)[0]
        ),
    )
    roll_rest = baux.pmap(
        s_fork_rest,
        baux.key(99),
        branches=4,
        branch_fn=lambda i, st, k: baux.digest(
            baux.scan(st, k, 3, eval_fn=fn, num_arms=2)[0]
        ),
    )
    assert roll_live == roll_rest and len(set(roll_live)) == 4


def test_freezeportfolio():
    bounds = np.tile([-3.0, 3.0], (4, 1))
    pipe = (
        baux.lhd(6)
        | baux.enn(k=4)
        | baux.thompson()
        | baux.regions(count=4, sharing="ellipsoid_ball")
    )
    s0 = baux.init(bounds, pipe, key=baux.key(101))

    def fn(x):
        return -np.sum((x - 0.35) ** 2, axis=1)

    s_warm, b_init = baux.ask(s0, 6)
    s_warm = baux.complete(s_warm, b_init.ids, fn(b_init.points))

    s_live, b1 = baux.ask(s_warm, 2)
    s_live, b2 = baux.ask(s_live, 2)
    s_live = baux.complete(s_live, [b2.ids[0]], fn(b2.points[:1]))
    s_live = baux.cancel(s_live, [b2.ids[1]])

    # Checkpoint while b1 is STILL in flight
    assert s_live.pending_ids is not None and len(s_live.pending_ids) == 2
    blob = baux.freeze(s_live)
    s_rest = baux.thaw(s0, blob)
    assert s_rest.pending_ids == s_live.pending_ids
    assert s_rest.epoch == s_live.epoch
    assert baux.digest(s_rest) == baux.digest(s_live)
    assert baux.freeze(s_rest) == blob

    # Resolve in-flight b1 on both live and restored states
    s_live_done = baux.complete(s_live, b1.ids, fn(b1.points))
    s_rest_done = baux.complete(s_rest, b1.ids, fn(b1.points))
    assert s_rest_done.pending_ids is None
    assert baux.digest(s_rest_done) == baux.digest(s_live_done)

    s_live_next, bn_live = baux.ask(s_live_done, 2)
    s_rest_next, bn_rest = baux.ask(s_rest_done, 2)
    assert np.array_equal(bn_live.points, bn_rest.points)
    assert baux.digest(s_live_next) == baux.digest(s_rest_next)

    # Gate 3 adversarial inputs across FFI
    with pytest.raises(TypeError):
        baux.thaw(s0, 12345)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        baux.thaw(s0, b"")
    with pytest.raises(ValueError):
        baux.thaw(s0, blob[:-1] + bytes([blob[-1] ^ 0xFF]))
    s_other_bounds = baux.init(np.tile([-1.0, 1.0], (4, 1)), pipe, key=baux.key(101))
    with pytest.raises(ValueError):
        baux.thaw(s_other_bounds, blob)
    s_single = baux.init(bounds, baux.lhd(6) | baux.enn(k=4), key=baux.key(101))
    with pytest.raises(ValueError):
        baux.thaw(s_single, blob)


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


def test_bogeometry():
    sp = baux.Space(
        {
            "opt": baux.Categorical(["adam", "muon", "sgd"]),
            "th": baux.Periodic(),
            "lr": baux.Log(1e-4, 1.0),
        }
    )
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
            k=3,
            num_samples=8,
            metric_learning="auto",
            geometry="hyperbolic",
            local_k=2,
        ),
        baux.calibrate(aff),
        baux.ucb(),
    )
    s_euc = baux.init(sp, cfg_euc)
    s_hyp = baux.init(sp, cfg_hyp)
    s_zero = baux.init(sp, baux.chain(baux.raasp(4), baux.zero()))
    s_conf = baux.with_geometry(s_euc, "conformal", local_k=2)
    assert s_euc.config.surrogate.tied_dims == sp.tied_dims
    assert s_zero.config.candidates.tied_dims == sp.tied_dims
    assert s_conf.config.surrogate.geometry == "conformal"

    s1_e, b_e = baux.ask(s_euc, 4)
    y_warm = -np.sum(b_e.points**2, axis=1)
    s2_e, mu_e = baux.tell(s1_e, b_e, y_warm)
    s1_h, _ = baux.ask(s_hyp, 4)
    _s2_h, mu_h = baux.tell(s1_h, b_e.points, y_warm)
    assert not np.allclose(mu_e, mu_h)
    assert s2_e.lengthscales is not None and s2_e.metric_weights is not None

    _s3_e, b3_e = baux.ask(s2_e, 2)
    assert b3_e.weights is not None
    assert b3_e.params[0]["opt"] in ("adam", "muon", "sgd")
    assert s2_e.best_params["opt"] in ("adam", "muon", "sgd")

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
    assert (
        np.all(np.isfinite(mu_on))
        and s_on2.metric_weights[-1] > s_on2.metric_weights[0]
    )


def test_largepools():
    bounds = np.tile([-2.0, 2.0], (16, 1))
    samplers = (
        (baux.raasp(6, num_candidates=32), 32),
        (baux.sobol(128), 128),
        (baux.uniform_pert(64), 64),
    )
    for pert_tf, pool_size in samplers:
        cfg = baux.chain(
            baux.lhd(4),
            pert_tf,
            baux.enn(k=4, num_samples=16),
            baux.ucb(),
        )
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
    assert m_batch.points.shape == (3, 16)
    assert sr.telemetry.num_candidates == 3 * 128
    sr = baux.complete(sr, m_batch.ids, -np.sum(m_batch.points**2, axis=1))
    assert sr.num_observations == 7 and sr.pending_ids is None


def test_fbipsharing():
    bounds = np.tile([-1.0, 1.0], (12, 1))
    cfg = baux.chain(
        baux.lhd(16),
        baux.raasp(6, num_candidates=64),
        baux.enn(k=5, num_samples=12),
        baux.ucb(),
    )
    st = baux.init(bounds, cfg, key=baux.key(2026))
    for step in range(20):
        st, batch = baux.ask(st, 16)
        y = -np.sum((batch.points - 0.1) ** 2, axis=1) + 0.01 * float(step)
        st, _ = baux.tell(st, batch, y)
    assert st.num_observations == 320

    branch_a = st.fork(baux.key(11))
    branch_b = st.fork(baux.key(22))
    assert branch_a._opt.shares_storage(st._opt)
    assert branch_b._opt.shares_storage(st._opt)
    assert branch_a._opt.shares_storage(branch_b._opt)

    sa1, ba = baux.ask(branch_a, 4)
    sb1, bb = baux.ask(branch_b, 4)
    sa2, _ = baux.tell(sa1, ba, np.full(4, 10.0))
    sb2, _ = baux.tell(sb1, bb, np.full(4, -25.0))
    assert st.num_observations == 320
    assert sa2.num_observations == 324 and sb2.num_observations == 324
    assert sa2.best_y == 10.0 and sb2.best_y < 10.0
    assert baux.digest(sa2) != baux.digest(sb2)

    def eval_branch(idx: int, cur: baux.OptimizerState, bk: baux.Key):
        fin, _, tr = baux.scan(
            cur,
            bk,
            2,
            eval_fn=lambda x: -np.sum((x - 0.05 * float(idx)) ** 2, axis=1),
            num_arms=4,
        )
        return fin.num_observations, fin.digest(), tr[-1]["best_y"]

    res = baux.pmap(st, baux.key(909), branches=6, branch_fn=eval_branch)
    assert len(res) == 6
    assert all(n == 328 for n, _, _ in res)
    assert len({d for _, d, _ in res}) == 6
    assert st.num_observations == 320


def test_morbomanifold():
    from dataclasses import replace as dc_replace

    from baux.turbo.config import (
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
            f1 = -np.sum((batch.points - 0.3) ** 2, axis=1)
            f2 = -np.sum((batch.points + 0.3) ** 2, axis=1)
            y = np.column_stack([f1, f2])
            yv = np.full_like(y, 0.01)
            st, _ = baux.tell(st, batch, y, y_var=yv)
        assert st.num_observations == 9
        assert st.y_obs.shape == (9, 2)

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


def test_deviceerrors():
    import sys

    from baux.turbo.config.surrogate import ExternalSurrogate

    bounds = np.tile([-1.0, 1.0], (4, 1))
    cfg = baux.chain(baux.lhd(4), baux.raasp(4, num_candidates=16), baux.enn(k=3))
    cpu_st = baux.init(bounds, cfg, key=baux.key(12))
    assert cpu_st.device == "cpu"

    with pytest.raises(ValueError, match="device"):
        baux.init(bounds, cfg, device="tpu")
    with pytest.raises(TypeError, match="device"):
        baux.init(bounds, cfg, device=123)  # type: ignore[arg-type]

    if sys.platform == "darwin":
        with pytest.raises(ValueError, match=r"(?i)cuda"):
            baux.init(bounds, cfg, device="cuda")
        with pytest.raises(ValueError, match=r"(?i)gp|surrogate|cpu"):
            baux.init(bounds, baux.chain(baux.lhd(4), baux.gp()), device="metal")
        ext_cfg = baux.OptimizerConfig(surrogate=ExternalSurrogate(lambda: object()))
        with pytest.raises(ValueError, match=r"(?i)gp|surrogate|cpu"):
            baux.init(bounds, ext_cfg, device="metal")


def test_metalinit():
    import sys

    if sys.platform != "darwin":
        pytest.skip("Apple Silicon Metal GPU tests require macOS")

    bounds = np.tile([-2.0, 2.0], (8, 1))
    auto_cfg = baux.chain(baux.lhd(4), baux.sobol(64), baux.enn(k=4), baux.ucb())
    auto_st = baux.init(bounds, auto_cfg, key=baux.key(7), device="auto")
    assert auto_st.device == "metal"
    dev_st = baux.init(bounds, auto_cfg, key=baux.key(7), device=baux.Device("metal"))
    assert dev_st.device == "metal"
    assert baux.digest(auto_st) == baux.digest(dev_st)

    for pert_tf in (baux.raasp(6, num_candidates=64), baux.sobol(64)):
        cfg = baux.chain(
            baux.lhd(4),
            pert_tf,
            baux.enn(k=4, num_samples=16),
            baux.ucb(),
        )
        assert cfg.acquisition.beta == 1.0
        s0 = baux.init(bounds, cfg, key=baux.key(64), device="metal")
        assert s0.device == "metal"
        assert baux.digest(s0) == baux.digest(
            baux.init(bounds, cfg, key=baux.key(64), device="metal")
        )

        s1, warm = baux.ask(s0, 4)
        assert warm.points.shape == (4, 8)
        assert np.all((warm.points >= -2.0) & (warm.points <= 2.0))
        s2, mu_w = baux.tell(s1, warm, -np.sum(warm.points**2, axis=1))
        assert s2.device == "metal" and s2.num_observations == 4
        assert np.all(np.isfinite(mu_w))

        s3, batch = baux.ask(s2, 4)
        assert batch.points.shape == (4, 8)
        assert s3.telemetry.num_candidates == 64
        assert np.all((batch.points >= -2.0) & (batch.points <= 2.0))
        assert len({row.tobytes() for row in batch.points}) == 4
        s4, mu_a = baux.tell(s3, batch, -np.sum((batch.points - 0.25) ** 2, axis=1))
        assert s4.num_observations == 8
        assert s4.best_x is not None and s4.best_y is not None
        assert s4.x_obs.shape == (8, 8) and s4.y_obs.shape == (8, 1)
        assert np.all(np.isfinite(mu_a))

        blob = baux.freeze(s4)
        s4_rest = baux.thaw(s0, blob)
        assert s4_rest.device == "metal"
        assert s4_rest.num_observations == s4.num_observations == 8
        assert s4_rest.epoch == s4.epoch and s4_rest.seed == s4.seed
        assert np.array_equal(s4_rest.x_obs, s4.x_obs)
        assert np.array_equal(s4_rest.y_obs, s4.y_obs)
        assert baux.freeze(s4_rest) == blob

        fa = s4.fork(baux.key(101))
        fb = s4.fork(baux.key(202))
        assert fa.device == "metal" and fb.device == "metal"
        assert fa._opt.shares_storage(s4._opt)
        assert fb._opt.shares_storage(s4._opt)
        sa, ba = baux.ask(fa, 4)
        sb, bb = baux.ask(fb, 4)
        sa2, _ = baux.tell(sa, ba, np.full(4, 12.0))
        sb2, _ = baux.tell(sb, bb, np.full(4, -30.0))
        assert s4.num_observations == 8
        assert sa2.num_observations == 12 and sb2.num_observations == 12
        assert baux.digest(sa2) != baux.digest(sb2)

    scan_cfg = baux.chain(
        baux.lhd(4),
        baux.raasp(6, num_candidates=64),
        baux.enn(k=3, num_samples=12),
        baux.ucb(),
    )
    root = baux.init(bounds, scan_cfg, key=baux.key(314), device="metal")
    fin, nk, traces = baux.scan(
        root,
        baux.key(19),
        3,
        eval_fn=lambda pts: -np.sum((pts - 0.2) ** 2, axis=1),
        num_arms=4,
    )
    assert fin.device == "metal" and fin.num_observations == 12
    assert root.num_observations == 0 and nk != baux.key(19)
    assert len(traces) == 3 and traces[-1]["digest"] == baux.digest(fin)

    def run_branch(idx: int, st: baux.OptimizerState, bk: baux.Key):
        shift = 0.15 * float(idx)
        end_st, _, tr = baux.scan(
            st,
            bk,
            2,
            eval_fn=lambda pts: -np.sum((pts - shift) ** 2, axis=1),
            num_arms=4,
        )
        return end_st.device, baux.digest(end_st), tr[-1]["best_y"]

    out_a = baux.pmap(root, baux.key(808), 4, run_branch)
    out_b = baux.pmap(root, baux.key(808), 4, run_branch)
    assert out_a == out_b
    assert all(dev == "metal" for dev, _, _ in out_a)
    assert len({dig for _, dig, _ in out_a}) == 4


def test_metalregions():
    import sys

    if sys.platform != "darwin":
        pytest.skip("Apple Silicon Metal GPU tests require macOS")

    bounds = np.tile([-2.0, 2.0], (6, 1))
    reg_cfg = baux.chain(
        baux.lhd(4),
        baux.raasp(4, num_candidates=64),
        baux.enn(k=3, num_samples=12),
        baux.ucb(),
        baux.regions(3, sharing="box_contain"),
    )
    sr = baux.init(bounds, reg_cfg, key=baux.key(303), device="metal")
    assert sr.device == "metal" and sr.num_regions == 3

    sr, warm = baux.ask(sr, 4)
    assert sr.pending_ids is not None and len(sr.pending_ids) == 4
    sr = baux.complete(sr, warm.ids, -np.sum(warm.points**2, axis=1))
    assert sr.pending_ids is None and sr.num_observations == 4

    sr, batch = baux.ask(sr, 3)
    assert batch.points.shape == (3, 6)
    assert sr.pending_ids is not None and len(sr.pending_ids) == 3
    sr_part = baux.complete(
        sr,
        [batch.ids[0], batch.ids[2]],
        -np.sum(batch.points[[0, 2]] ** 2, axis=1),
    )
    assert sr_part.pending_ids == (batch.ids[1].value,)
    sr_done = baux.cancel(sr_part, [batch.ids[1]])
    assert sr_done.pending_ids is None
    assert sr_done.num_observations == 6
    assert sr_done.device == "metal"

    sr_next, b_next = baux.ask(sr_done, 3)
    assert b_next.points.shape == (3, 6)
    sr_fin = baux.complete(sr_next, b_next.ids, -np.sum(b_next.points**2, axis=1))
    assert sr_fin.num_observations == 9 and baux.digest(sr_fin) != baux.digest(sr_done)

    rst_cfg = baux.chain(
        baux.lhd(2),
        baux.raasp(4, num_candidates=64),
        baux.enn(k=2, num_samples=8),
        baux.ucb(),
        baux.tr_bounds(length_init=0.05, length_min=0.04, length_max=0.2),
        baux.regions(2, sharing="box_contain", failure_tolerance=1),
    )
    st_r = baux.init(bounds, rst_cfg, key=baux.key(404), device="metal")
    st_r, w_r = baux.ask(st_r, 2)
    st_r = baux.complete(st_r, w_r.ids, np.array([10.0, 9.0]))
    for step_idx in range(4):
        st_r, b_r = baux.ask(st_r, 4)
        assert 1 <= b_r.points.shape[0] <= 4
        assert len(b_r.ids) == b_r.points.shape[0]
        y_fail = np.full(b_r.points.shape[0], -100.0 - float(step_idx))
        st_r = baux.complete(st_r, b_r.ids, y_fail)
        assert st_r.pending_ids is None

    single_rst = baux.chain(
        baux.lhd(2),
        baux.raasp(4, num_candidates=64),
        baux.enn(k=2, num_samples=8),
        baux.ucb(),
        baux.tr_bounds(length_init=0.05, length_min=0.04, length_max=0.2),
    )
    st_s = baux.init(bounds, single_rst, key=baux.key(405), device="metal")
    st_s, w_s = baux.ask(st_s, 2)
    st_s, _ = baux.tell(st_s, w_s, np.array([10.0, 9.0]))
    for step_idx in range(8):
        st_s, b_s = baux.ask(st_s, 4)
        assert 1 <= b_s.points.shape[0] <= 4
        assert len(b_s.ids) == b_s.points.shape[0]
        st_s, _ = baux.tell(
            st_s, b_s, np.full(b_s.points.shape[0], -100.0 - float(step_idx))
        )


def test_metalmorbo():
    import sys
    from dataclasses import replace as dc_replace

    if sys.platform != "darwin":
        pytest.skip("Apple Silicon Metal GPU tests require macOS")

    from baux.turbo.config import (
        MorboTrustRegion,
        MultiObjectiveConfig,
        Rescalarize,
        RescalePolicy,
    )

    bounds = np.tile([-1.5, 1.5], (6, 1))
    base_cfg = baux.chain(
        baux.lhd(6),
        baux.sobol(64, num_pert=4),
        baux.enn(k=4, num_samples=12),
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
        st = baux.init(bounds, morbo_cfg, key=baux.key(71), device="metal")
        assert st.device == "metal"
        for _ in range(3):
            st, batch = baux.ask(st, 4)
            assert batch.points.shape == (4, 6)
            f1 = -np.sum((batch.points - 0.3) ** 2, axis=1)
            f2 = -np.sum((batch.points + 0.3) ** 2, axis=1)
            y = np.column_stack([f1, f2])
            yv = np.full_like(y, 0.01)
            st, _ = baux.tell(st, batch, y, y_var=yv)
        assert st.device == "metal"
        assert st.num_observations == 12
        assert st.y_obs.shape == (12, 2)
        assert st.best_x is not None and st.best_y is not None


def test_cpuevals(tmp_path):
    from evals.python.eval_cpu import run_cpu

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
    assert not echoed.flags.writeable
    assert s2.num_observations == 4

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
    assert len(traces) == 4
    assert st.num_observations == 18
    assert st.best_y is not None and np.isfinite(st.best_y)


def test_scalex():
    bounds = np.tile([-3.0, 3.0], (8, 1))
    pipe = baux.chain(
        baux.lhd(8),
        baux.raasp(8, num_candidates=128),
        baux.enn(k=5, num_samples=16, scale_x=True),
        baux.ucb(1.0),
    )
    st = baux.init(bounds, pipe, seed=23)
    rng = np.random.default_rng(23)
    xw = rng.uniform(-3.0, 3.0, size=(300, 8))
    yw = -np.sum(xw * xw, axis=1)
    st, _ = baux.tell(st, xw, yw, return_mu=False)

    branch = st.fork(baux.key(101))
    xb = rng.uniform(-3.0, 3.0, size=(6, 8))
    yb = -np.sum((xb - 0.5) ** 2, axis=1)
    branch, _ = baux.tell(branch, xb, yb, return_mu=False)
    assert st.shares_slabs(branch) is True

    merged, echoed = baux.import_observations(st, xb, yb, return_mu=False)
    np.testing.assert_array_equal(echoed, yb)
    assert merged.num_observations == 306


def test_portfolio():
    bounds = np.tile([-2.0, 2.0], (6, 1))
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
    spec = baux.portfolio(arm1, arm2, exploration=0.8, share_data=True)
    ps = baux.init(bounds, spec, seed=31)
    rng = np.random.default_rng(31)
    xw = rng.uniform(-2.0, 2.0, size=(280, 6))
    yw = -np.sum((xw - 0.2) ** 2, axis=1)
    ps, _ = baux.tell(ps, xw, yw, return_mu=False)
    assert ps.shares_slabs() is True

    def fn(x: np.ndarray) -> np.ndarray:
        return -np.sum((x - 0.2) ** 2, axis=1)

    ps, _, traces = baux.scan(ps, ps.key, 3, fn, num_arms=4)
    assert len(traces) == 3
    assert ps.num_observations == 292
    assert ps.shares_slabs() is True
    mu = baux.posterior_mu(ps, xw[:5])
    assert mu.shape == (5, 1) or mu.shape == (5,)
    ps_fork = ps.fork(baux.key(77))
    assert ps_fork.digest() != ps.digest()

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
    hp = baux.init(bounds, het, seed=41)
    hp, _, _ = baux.scan(hp, hp.key, 3, fn, num_arms=4)
    assert hp.num_observations == 12
    hp, _ = baux.step(hp, fn, num_arms=8)
    assert hp.num_observations == 20
    assert hp.arms[0].num_observations == 20
    assert hp.arms[1].num_observations == 20


def test_threadsafety():
    import threading

    bounds = np.tile([-2.0, 2.0], (4, 1))
    st = baux.init(bounds, baux.lhd(4) | baux.enn(k=3) | baux.ucb(1.0), seed=19)
    st, batch = baux.ask(st, 6)
    st, _ = baux.tell(st, batch, -np.sum(batch.points**2, axis=1))
    st, b2 = baux.ask(st, 2)
    st, _ = baux.tell(st, b2, -np.sum(b2.points**2, axis=1))
    tel = st._opt.telemetry()
    es = baux.enn_init(st.x_obs, st.y_obs)
    params = baux.fit(es, k=3, seed=19)
    rparams = baux._rust.ENNParams(3, 1.0, 0.1)
    dev_post = None
    try:
        import torch

        if torch.backends.mps.is_available():
            esm = baux.enn_init(st.x_obs, st.y_obs, scale_x=False, device="metal")
            q_mps = torch.zeros((3, 4), dtype=torch.float32, device="mps")
            dev_post = esm.device_posterior(q_mps, params)
    except ImportError:
        pass
    xq = np.zeros((3, 4), dtype=np.float64)
    errs: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            assert params.k_neighbors == 3 and rparams.k_neighbors == 3
            assert tel.num_candidates >= 0
            if dev_post is not None:
                assert dev_post.mean.shape == (3, 1)
                assert dev_post.se.dtype == "float32"
            mu = baux.posterior_mu(st, xq + 0.05 * tid)
            post = baux.posterior(es, xq + 0.05 * tid, params=params)
            assert mu.shape[0] == 3 and post.mu.shape[0] == 3
        except BaseException as exc:
            errs.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errs


test_manifold_evals = test_manifolds
