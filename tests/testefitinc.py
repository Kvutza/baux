from __future__ import annotations

import baux
import numpy as np
import pytest
from baux._rust import ENN as _RustENN
from baux.enn.enn_state import ENNState
from baux.enn.posterior_flags import ENNParams
from enn_fixtures import bind_obs

bind_obs(_RustENN)


def _assertstep(
    prev_state: ENNState,
    state: ENNState,
    x_all: np.ndarray,
    y_all: np.ndarray,
    idx: int,
) -> None:
    assert len(prev_state) == idx and len(state) == idx + 1
    assert prev_state is not state
    assert prev_state.x.shape[0] == idx and state.x.shape[0] == idx + 1
    assert prev_state.y.shape[0] == idx and state.y.shape[0] == idx + 1
    if idx > 0:
        np.testing.assert_allclose(prev_state.x, x_all[:idx])
        np.testing.assert_allclose(prev_state.y, y_all[:idx])


def _asserthistory(
    states_history: list[ENNState], x_all: np.ndarray, y_all: np.ndarray
) -> None:
    for expected_len, hist_state in enumerate(states_history):
        assert len(hist_state) == expected_len
        assert hist_state.x.shape[0] == expected_len
        assert hist_state.y.shape[0] == expected_len
        if expected_len > 0:
            np.testing.assert_allclose(hist_state.x, x_all[:expected_len])
            np.testing.assert_allclose(hist_state.y, y_all[:expected_len])


def test_001():
    rng = np.random.default_rng(7)
    x_all = rng.standard_normal((12, 2))
    y_all = rng.standard_normal((12, 1))
    yvar_all = 0.01 * np.ones_like(y_all)

    init_state = baux.enn_init(np.empty((0, 2)), np.empty((0, 1)), np.empty((0, 1)))
    assert isinstance(init_state, ENNState) and len(init_state) == 0

    state, params, base_key = init_state, None, baux.key(7)
    states_history: list[ENNState] = [init_state]

    for i, (row_x, row_y, row_yvar) in enumerate(
        zip(x_all, y_all, yvar_all, strict=True)
    ):
        prev_state = state
        state = baux.append(
            state, row_x.reshape(1, -1), row_y.reshape(1, -1), row_yvar.reshape(1, -1)
        )
        _assertstep(prev_state, state, x_all, y_all, i)
        states_history.append(state)
        params = baux.fit(
            state,
            k=3,
            num_candidates=1,
            num_samples=8,
            warm=params,
            key=baux.fold(base_key, i),
        )
        assert isinstance(params, ENNParams) and params.k_neighbors == 3
        assert np.isfinite(params.epistemic_scale) and np.isfinite(
            params.aleatoric_scale
        )

    assert isinstance(params, ENNParams) and params.k_neighbors == 3
    assert np.isfinite(params.epistemic_scale) and params.epistemic_scale > 0.0
    _asserthistory(states_history, x_all, y_all)


def _replayinc(
    x_all: np.ndarray, y_all: np.ndarray, base_key
) -> tuple[ENNState, ENNParams | None]:
    state = baux.enn_init(np.empty((0, 2)), np.empty((0, 1)))
    params: ENNParams | None = None
    for i, (row_x, row_y) in enumerate(zip(x_all, y_all, strict=True)):
        state = baux.append(state, row_x.reshape(1, -1), row_y.reshape(1, -1))
        params = baux.fit(
            state,
            k=2,
            num_candidates=1,
            num_samples=6,
            warm=params,
            key=baux.fold(base_key, i),
        )
    return state, params


def _assertsameparams(left: ENNParams, right: ENNParams) -> None:
    assert left.k_neighbors == right.k_neighbors
    assert abs(left.epistemic_scale - right.epistemic_scale) < 1e-12
    assert abs(left.aleatoric_scale - right.aleatoric_scale) < 1e-12


def test_002():
    rng = np.random.default_rng(99)
    x_all = rng.standard_normal((8, 2))
    y_all = rng.standard_normal((8, 1))
    base_key = baux.key(99)

    state_a, params_a = _replayinc(x_all, y_all, base_key)
    state_b, params_b = _replayinc(x_all, y_all, base_key)

    assert params_a is not None and params_b is not None
    _assertsameparams(params_a, params_b)
    assert state_a.key == state_b.key

    state_batch = baux.enn_init(x_all, y_all)
    assert len(state_a) == len(state_batch) == 8
    np.testing.assert_allclose(state_a.x, state_batch.x)
    np.testing.assert_allclose(state_a.y, state_batch.y)

    eval_key = baux.key(42)
    p_from_inc = baux.fit(state_a, k=2, num_candidates=10, num_samples=5, key=eval_key)
    p_from_batch = baux.fit(
        state_batch, k=2, num_candidates=10, num_samples=5, key=eval_key
    )
    _assertsameparams(p_from_inc, p_from_batch)


def _checkappendguards(state_base: ENNState) -> None:
    mut_x = np.array([[100.0, 200.0]], dtype=float)
    mut_y = np.array([[300.0]], dtype=float)
    appended = baux.append(state_base, mut_x, mut_y)
    mut_x[0, 0] = -999.0
    mut_y[0, 0] = -999.0
    assert appended.x[-1, 0] == 100.0
    assert appended.y[-1, 0] == 300.0

    with pytest.raises(ValueError):
        baux.append(state_base, [[1.0, 2.0, 3.0]], [[1.0]])
    with pytest.raises(ValueError):
        baux.append(state_base, [[1.0, 2.0]], [[1.0]], y_var=[[0.01]])


def test_003():
    """Verify branching immutability, caller array safety, and append guards."""
    x_base = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]], dtype=float)
    y_base = np.array([[0.5], [1.5], [2.5]], dtype=float)
    state_base = baux.enn_init(x_base, y_base)
    base_key = state_base.key

    state_b1 = baux.append(
        state_base,
        np.array([[3.0, 3.0], [4.0, 4.0]], dtype=float),
        np.array([[3.5], [4.5]], dtype=float),
    )
    state_b2 = baux.append(
        state_base,
        np.array([[10.0, 10.0], [20.0, 20.0]], dtype=float),
        np.array([[10.5], [20.5]], dtype=float),
    )

    assert len(state_base) == 3 and len(state_b1) == 5 and len(state_b2) == 5
    np.testing.assert_allclose(state_base.x, x_base)
    np.testing.assert_allclose(state_base.y, y_base)
    assert state_base.key == base_key

    p_base = baux.fit(state_base, k=2, num_candidates=5, num_samples=3, key=baux.key(1))
    p_b1 = baux.fit(
        state_b1, k=2, num_candidates=5, num_samples=3, warm=p_base, key=baux.key(2)
    )
    p_b2 = baux.fit(
        state_b2, k=2, num_candidates=5, num_samples=3, warm=p_base, key=baux.key(2)
    )
    assert isinstance(p_b1, ENNParams) and isinstance(p_b2, ENNParams)
    assert len(state_base) == 3 and len(state_b1) == 5 and len(state_b2) == 5
    _checkappendguards(state_base)
