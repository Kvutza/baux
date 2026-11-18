"""Freeze/thaw checkpointing, FBIP slab sharing, and scale-x tests."""

from __future__ import annotations

import baux
import numpy as np
import pytest


def _freezestate():
    cfg = baux.chain(
        baux.lhd(8), baux.sobol(64), baux.enn(k=5, scale_x=True), baux.ucb()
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
    return s0, s


def _steppair(live, restored):
    for _ in range(2):
        live, b_live = baux.ask(live, 8)
        restored, b_rest = baux.ask(restored, 8)
        assert np.array_equal(b_live.points, b_rest.points) and b_live.ids == b_rest.ids
        assert baux.digest(live) == baux.digest(restored)
        y_fail = -500.0 - np.sum(b_live.points**2, axis=1)
        yv_fail = 0.02 + 0.001 * np.arange(8, dtype=float)
        live, _ = baux.tell(live, b_live, y_fail, y_var=yv_fail)
        restored, _ = baux.tell(restored, b_rest, y_fail, y_var=yv_fail)
        assert restored.tr_length == live.tr_length
        assert baux.digest(restored) == baux.digest(live)
    return restored, b_rest, y_fail


def test_freeze():
    s0, s = _freezestate()
    assert s.num_observations == 80 and s.epoch == 20
    assert abs(s.tr_length - 0.4) < 1e-12

    blob = baux.freeze(s)
    s_restored = baux.thaw(s0, blob)
    assert s_restored.num_observations == 80 and s_restored.epoch == s.epoch == 20
    assert s_restored.seed == s.seed and s_restored.tr_length == s.tr_length
    assert baux.digest(s_restored) == baux.digest(s) and baux.freeze(s_restored) == blob
    assert np.array_equal(s_restored.x_obs, s.x_obs)
    assert np.array_equal(s_restored.y_obs, s.y_obs)

    xq = np.linspace(-1.0, 1.0, 80).reshape(2, 40)
    assert np.array_equal(baux.posterior_mu(s_restored, xq), baux.posterior_mu(s, xq))

    s_after, b_rest, y_fail = _steppair(s, s_restored)
    assert abs(s_after.tr_length - 0.2) < 1e-12
    with pytest.raises(ValueError, match="y_var"):
        baux.tell(s_restored, b_rest, y_fail)


def test_freezepmap():
    cfg = baux.chain(
        baux.lhd(8), baux.sobol(64), baux.enn(k=5, scale_x=True), baux.ucb()
    )
    s0 = baux.init(np.tile([-3.0, 3.0], (40, 1)), cfg, key=baux.key(42))

    def fn(x):
        return -np.sum((x - 0.25) ** 2, axis=1)

    s_clean, _, _ = baux.scan(s0, baux.key(19), 6, eval_fn=fn, num_arms=4)
    s_fork = s_clean.fork(baux.key(777))
    assert baux.digest(s_fork) != baux.digest(s_clean)
    s_fork_rest = baux.thaw(s0, baux.freeze(s_fork))
    assert baux.digest(s_fork_rest) == baux.digest(s_fork)

    def branch(_, st, k):
        return baux.digest(baux.scan(st, k, 3, eval_fn=fn, num_arms=2)[0])

    roll_live = baux.pmap(s_fork, baux.key(99), branches=4, branch_fn=branch)
    roll_rest = baux.pmap(s_fork_rest, baux.key(99), branches=4, branch_fn=branch)
    assert roll_live == roll_rest and len(set(roll_live)) == 4


def _inflightportfolio() -> dict:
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
    return {
        "bounds": bounds,
        "pipe": pipe,
        "s0": s0,
        "s_live": s_live,
        "b1": b1,
        "fn": fn,
    }


def test_freezeportfolio():
    ctx = _inflightportfolio()
    s0, s_live, b1, fn = ctx["s0"], ctx["s_live"], ctx["b1"], ctx["fn"]
    assert s_live.pending_ids is not None and len(s_live.pending_ids) == 2
    blob = baux.freeze(s_live)
    s_rest = baux.thaw(s0, blob)
    assert s_rest.pending_ids == s_live.pending_ids and s_rest.epoch == s_live.epoch
    assert baux.digest(s_rest) == baux.digest(s_live) and baux.freeze(s_rest) == blob

    s_live_done = baux.complete(s_live, b1.ids, fn(b1.points))
    s_rest_done = baux.complete(s_rest, b1.ids, fn(b1.points))
    assert s_rest_done.pending_ids is None
    assert baux.digest(s_rest_done) == baux.digest(s_live_done)

    s_live_next, bn_live = baux.ask(s_live_done, 2)
    s_rest_next, bn_rest = baux.ask(s_rest_done, 2)
    assert np.array_equal(bn_live.points, bn_rest.points)
    assert baux.digest(s_live_next) == baux.digest(s_rest_next)


def test_thawguards():
    ctx = _inflightportfolio()
    bounds, pipe, s0, s_live = ctx["bounds"], ctx["pipe"], ctx["s0"], ctx["s_live"]
    blob = baux.freeze(s_live)
    with pytest.raises(TypeError):
        baux.thaw(s0, 12345)  # ty: ignore[invalid-argument-type]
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


def _checkfbipforks(st):
    branch_a, branch_b = st.fork(baux.key(11)), st.fork(baux.key(22))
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
    _checkfbipforks(st)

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
    assert len(res) == 6 and all(n == 328 for n, _, _ in res)
    assert len({d for _, d, _ in res}) == 6 and st.num_observations == 320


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
