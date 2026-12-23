"""Functional ENN, keys, Stiefel geometry, and quantization-surface tests."""

from __future__ import annotations

import baux
import numpy as np
import pytest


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
