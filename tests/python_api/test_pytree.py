"""Tests for PyTree bounds, MLP specs, and categorical embeddings."""

from __future__ import annotations

from dataclasses import dataclass

import baux
import numpy as np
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
    assert isinstance(tree, dict)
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
    assert isinstance(stacked, dict)
    assert stacked["encoder"].weight.shape == (2, 4, 3)
    assert stacked["head"].shape == (2, 2, 4)
    np.testing.assert_allclose(baux.ravel(stacked, spec), batch_flat)


def test_mlpspec():
    spec = mlp_spec([(8, 4), (2, 8)], low=-0.5, high=0.5)
    assert spec.dim == (8 * 4 + 8) + (2 * 8 + 2)
    flat = np.full(spec.dim, 0.1, dtype=float)
    params = spec.unflatten(flat)
    assert isinstance(params, list)
    obs = np.ones(4, dtype=float)
    out = mlp_forward(params, obs, act=np.tanh)
    assert out.shape == (2,)
    assert np.all(np.isfinite(out))


def test_categorical():
    cat = categorical(["adam", "muon", "sgd"], separation=3.0)
    spec = baux.pytree_bounds(
        {"lr": 0.01, "opt": cat, "w": np.zeros(2)}, low=-1.0, high=1.0
    )
    assert spec.dim == 6 and spec.tied_dims == ((1, 2, 3),)
    vec = baux.ravel({"lr": 0.5, "opt": "muon", "w": np.array([0.2, -0.3])}, spec)
    assert np.allclose(vec[1:4], [0.0, 1.0, 0.0])
    restored = baux.unflatten(vec, spec)
    assert isinstance(restored, dict)
    assert restored["opt"] == "muon" and np.allclose(restored["w"], [0.2, -0.3])


def test_spaceflatcoercion():
    sp = baux.Space(
        {
            "lr": baux.Log(1e-4, 1e-1),
            "theta": baux.Periodic(),
            "mix": baux.Simplex(3),
            "opt": categorical(["adam", "muon", "sgd"]),
        }
    )
    s0 = baux.init(sp, baux.lhd(2) | baux.enn(k=2, num_samples=4) | baux.ucb(), seed=5)
    s1, batch = baux.ask(s0, 3)
    y = -np.sum(batch.points**2, axis=1)
    s_flat, mu_flat = baux.tell(s1, batch.points, y)
    s_tree, mu_tree = baux.tell(s1, batch.params, y)
    assert s_flat.num_observations == 3 and s_tree.num_observations == 3
    assert np.all(np.isfinite(mu_flat)) and np.all(np.isfinite(mu_tree))
    pred_flat = baux.posterior_mu(s_flat, batch.points)
    pred_tree = baux.posterior_mu(s_flat, batch.params)
    assert pred_flat.shape == pred_tree.shape == (3, 1)


def test_manifoldextremes():
    wide = baux.Log(1e-300, 1e300)
    for val in (1e-300, 1e-15, 1.0, 1e15, 1e300):
        enc = wide.encode(val)
        dec = wide.decode(enc)
        assert np.all(np.isfinite(enc)) and np.isfinite(dec)
        assert abs(np.log(dec / val)) < 1e-10
    batch = np.array([1e-300, 1.0, 1e300])
    assert np.all(np.isfinite(wide.decode(wide.encode(batch))))

    simp = baux.Simplex(2)
    for vec, want in (
        ([1e200, 1e200], [0.5, 0.5]),
        ([1e308, 1e308], [0.5, 0.5]),
        ([1e-300, 2e-300], [0.2, 0.8]),
        ([np.inf, 1.0], [1.0, 0.0]),
        ([np.nan, 1.0], [0.5, 0.5]),
    ):
        dec = simp.decode(np.array(vec, dtype=float))
        assert np.all(np.isfinite(dec)) and np.allclose(dec, want, atol=1e-12)

    per = baux.Periodic(0.0, 2.0 * np.pi)
    for theta in (1e308, -1e308):
        enc = per.encode(theta)
        dec = per.decode(enc)
        assert np.all(np.isfinite(enc)) and np.isfinite(dec)
        err = abs(np.angle(np.exp(1j * (dec - (theta % (2.0 * np.pi))))))
        assert err < 1e-8
