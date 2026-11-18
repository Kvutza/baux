"""Tests for the functional Python frontend API (PyTrees, combinators, pure state)."""

from __future__ import annotations

import baux
import numpy as np
import pytest
from baux.pytree import mlp_spec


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
    assert isinstance(cfg1.trust_region, baux.RegionalSearchPolicy)
    assert cfg1.trust_region.count == 3
    assert cfg1.trust_region.sharing == "ellipsoid_ball"

    cfg_zero = baux.chain(baux.sobol(32), baux.zero(), baux.random_acq())
    assert cfg_zero.candidates.num_candidates == 32

    cfg_pareto = baux.chain(
        baux.uniform_pert(32), baux.enn(k=8, num_samples=None), baux.pareto()
    )
    assert isinstance(cfg_pareto.surrogate, baux.ENNSurrogate)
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
    assert isinstance(b1.stacked, list) and isinstance(b1.stacked[0], dict)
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
    assert not np.allclose(out_plain.mu, baux.posterior(s_mod, xq, p).mu)
    assert not np.allclose(out_plain.mu, baux.posterior(s_auto, xq, p).mu)
    assert not np.allclose(
        baux.sample(s_plain, xq, p, seeds=[7, 8])[0],
        baux.sample(s_mod, xq, p, seeds=[7, 8])[0],
    )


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


def _checkthread(tid: int, ctx: tuple) -> None:
    st, es, params, rparams, tel, dev_post, xq = ctx
    assert params.k_neighbors == 3 and rparams.k_neighbors == 3
    assert tel.num_candidates >= 0
    if dev_post is not None:
        assert dev_post.mean.shape == (3, 1)
        assert dev_post.se.dtype == "float32"
    mu = baux.posterior_mu(st, xq + 0.05 * tid)
    post = baux.posterior(es, xq + 0.05 * tid, params=params)
    assert mu.shape[0] == 3 and post.mu.shape[0] == 3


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
    from baux import _rust

    params = baux.fit(es, k=3, seed=19)
    rparams = _rust.ENNParams(3, 1.0, 0.1)
    dev_post = None
    try:
        import torch

    except ImportError:
        torch = None
    if torch is not None and torch.backends.mps.is_available():
        esm = baux.enn_init(st.x_obs, st.y_obs, scale_x=False, device="metal")
        q_mps = torch.zeros((3, 4), dtype=torch.float32, device="mps")
        dev_post = esm.device_posterior(q_mps, params)
    ctx = (st, es, params, rparams, tel, dev_post, np.zeros((3, 4), dtype=np.float64))
    errs: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            _checkthread(tid, ctx)
        except BaseException as exc:
            errs.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errs


def test_transformpickle():
    import pickle

    pipe = (
        baux.lhd(4)
        | baux.raasp(8, num_candidates=32)
        | baux.enn(k=5, num_samples=16)
        | baux.ucb(1.25)
        | baux.tr_bounds(length_init=0.6, length_min=0.05, length_max=1.2)
        | baux.regions(2, sharing="ellipsoid_ball")
    )
    restored = pickle.loads(pickle.dumps(pipe))  # noqa: S301
    assert restored() == pipe()
    assert (
        pickle.loads(pickle.dumps(baux.lookahead(1.5)))()  # noqa: S301
        == baux.lookahead(1.5)()
    )


def test_scankwargs():
    bounds = np.array([[-2.0, 2.0], [-2.0, 2.0]])
    s0 = baux.init(bounds, baux.lhd(2) | baux.zero(), seed=13)

    def obj(pts: np.ndarray) -> np.ndarray:
        return -np.sum(pts**2, axis=-1)

    s_pos, k_pos, tr_pos = baux.scan(s0, baux.key(5), 3, obj, 2)
    s_kw, k_kw, tr_kw = baux.scan(s0, key=baux.key(5), steps=3, eval_fn=obj, num_arms=2)
    s_mix, k_mix, tr_mix = baux.scan(s0, baux.key(5), 3, eval_fn=obj, num_arms=2)
    assert s_pos.digest() == s_kw.digest() == s_mix.digest()
    assert k_pos == k_kw == k_mix
    assert len(tr_pos) == len(tr_kw) == len(tr_mix) == 3
    with pytest.raises(TypeError, match="requires steps and eval_fn"):
        baux.scan(s0, baux.key(5))  # ty: ignore[invalid-argument-type]


def test_completecontract():
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    cfg = (
        baux.lhd(2) | baux.enn(k=2, num_samples=None) | baux.pareto() | baux.regions(2)
    )
    s0 = baux.init(bounds, cfg, seed=21)
    s1, batch = baux.ask(s0, 2)
    y_multi = np.column_stack([-np.sum(batch.points**2, axis=1), batch.points[:, 0]])
    with pytest.raises(ValueError, match="scalar"):
        baux.complete(s1, batch, y_multi)
    y_scalar = -np.sum(batch.points**2, axis=1).reshape(-1, 1)
    y_var = np.full_like(y_scalar, 0.05)
    s2 = baux.complete(s1, batch, y_scalar, y_var=y_var)
    assert s2.num_observations == 2
    assert s2.y_obs.shape == (2, 1)
