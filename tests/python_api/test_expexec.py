"""Execution, caching, runner, and guard tests for `baux.experiment`."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import baux
import numpy as np
import pytest
from baux.experiment import ablate, gaussian, single_state

ROOT = Path(__file__).resolve().parents[2]
HAS_RUST = importlib.util.find_spec("baux.baux_rust") is not None


def _sphere(x: np.ndarray) -> np.ndarray:
    return -np.sum(x**2, axis=-1)


def _findrunner() -> Path | None:
    env = os.environ.get("BAUX_RUNNER_EXECUTABLE", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    return None


def _setrunnerenv(
    monkeypatch: pytest.MonkeyPatch, runner: Path, tmp_path: Path
) -> None:
    env_map = {
        "BAUX_RUNNER_EXECUTABLE": str(runner.resolve()),
        "BAUX_WORKSPACE": str(tmp_path),
        "BUILD_WORKSPACE_DIRECTORY": str(tmp_path),
        "BAUX_OPT_CODE_TAG": "test-v1",
        "BAUX_INCREMENTAL_SYNTHETIC": "1",
        "BAUX_INCREMENTAL_DIR": str(tmp_path / "inc"),
    }
    for key, value in env_map.items():
        monkeypatch.setenv(key, value)


@pytest.mark.skipif(not HAS_RUST, reason="baux_rust extension unavailable")
def test_localstudy(tmp_path: Path) -> None:
    sphere = baux.task.fn("sphere-3d", _sphere, [[-2.0, 2.0]] * 3)
    base = baux.study(
        tasks=[sphere],
        arms=ablate(
            "rand",
            baux.zero() | baux.lhd(num_init=4),
            enn=baux.enn(k=4, num_samples=4) | baux.ucb(beta=1.0),
        ),
        rounds=6,
        reps=3,
        rungs=[3, 6],
    )

    plan0 = baux.run(base, plan=True, out=tmp_path, quiet=True)
    assert plan0.kind == "plan" and len(plan0.plan) == 2
    assert all(r.cold == 3 and r.cutoff == 0 for r in plan0.plan)

    res1 = baux.run(base, out=tmp_path, quiet=True)
    assert res1.kind == "study" and len(res1.reports) == 1
    rep = res1.reports[0]
    assert rep.horizon == 6 and rep.common_reps == (0, 1, 2)
    assert rep.init_drift == 0.0 and len(rep.arms) == 2
    for fname in ("report.json", "manifest.json", "arms.json"):
        assert Path(res1.run_dirs[0], fname).is_file()

    plan1 = baux.run(base, plan=True, out=tmp_path, quiet=True)
    assert all(r.cutoff == 3 and r.cold == 0 for r in plan1.plan)

    plan2 = baux.run(base, plan=True, rounds=10, out=tmp_path, quiet=True)
    assert all(r.resume == 3 and r.cold == 0 for r in plan2.plan)

    res2 = baux.run(base, rounds=10, out=tmp_path, quiet=True)
    assert res2.reports[0].horizon == 10 and res2.reports[0].init_drift == 0.0

    frozen_res = baux.run(
        base, argv=["rounds=14", "--freeze", "--arms", "enn"], quiet=True
    )
    assert frozen_res.kind == "frozen" and frozen_res.frozen["rounds"] == 14


def test_runnerexec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = _findrunner()
    if runner is None:
        pytest.skip("BAUX_RUNNER_EXECUTABLE not configured")
    _setrunnerenv(monkeypatch, runner, tmp_path)

    exp = baux.study(
        tasks=[baux.task.tokagym()],
        arms=ablate(
            "rand",
            baux.zero() | gaussian(4),
            enn=baux.enn(k=6, num_samples=4),
            ssbo=baux.enn(k=6, num_samples=4) | single_state(),
        ),
        rounds=4,
        reps=2,
        device="cpu",
        rungs=[2, 4],
        seed=3,
    )
    plan = baux.run(exp, plan=True, arms=["enn"], quiet=True)
    assert plan.kind == "plan" and len(plan.plan) == 2

    out = baux.run(exp, arms=["enn"], quiet=True)
    assert out.kind == "study" and len(out.reports) == 1
    assert out.reports[0].horizon == 4 and len(out.reports[0].arms) == 2
    assert Path(out.run_dirs[0], "manifest.json").is_file()

    monkeypatch.setenv("BAUX_WORKSPACE", str(ROOT))
    monkeypatch.setenv("BUILD_WORKSPACE_DIRECTORY", str(ROOT))
    assert baux.history(limit=5, as_json=True) is not None


@pytest.mark.skipif(not HAS_RUST, reason="baux_rust extension unavailable")
def test_cacheinvalidation(tmp_path: Path) -> None:
    scale_a, scale_b = 1.0, 2.0
    t_a = baux.task.fn("dyn", lambda x: -scale_a * np.sum(x**2, axis=-1), [[-1, 1]] * 2)
    t_b = baux.task.fn("dyn", lambda x: -scale_b * np.sum(x**2, axis=-1), [[-1, 1]] * 2)
    arms = [baux.arm("rand", baux.zero() | baux.lhd(num_init=2), baseline=True)]
    s_a = baux.study(tasks=[t_a], arms=arms, rounds=3, reps=1)
    s_b = baux.study(tasks=[t_b], arms=arms, rounds=3, reps=1)
    baux.run(s_a, out=tmp_path, quiet=True)
    p_a = baux.run(s_a, plan=True, out=tmp_path, quiet=True)
    p_b = baux.run(s_b, plan=True, out=tmp_path, quiet=True)
    assert p_a.plan[0].cutoff == 1 and p_b.plan[0].cold == 1

    arms_f = [
        baux.arm(
            "rand",
            baux.zero()
            | baux.lhd(num_init=2)
            | baux.experiment.manifold_opts(scale_x=True),
            baseline=True,
        )
    ]
    p_f = baux.run(
        baux.study(tasks=[t_a], arms=arms_f, rounds=3, reps=1),
        plan=True,
        out=tmp_path,
        quiet=True,
    )
    assert p_f.plan[0].cold == 1


@pytest.mark.skipif(not HAS_RUST, reason="baux_rust extension unavailable")
def test_taskguards(tmp_path: Path) -> None:
    t_a = baux.task.fn("dyn", lambda x: -np.sum(x**2, axis=-1), [[-1, 1]] * 2)
    arms = [baux.arm("rand", baux.zero() | baux.lhd(num_init=2), baseline=True)]

    bad_nan = baux.task.fn("bad", lambda x: np.full(len(x), np.nan), [[-1, 1]] * 2)
    with pytest.raises(ValueError, match="non-finite"):
        baux.run(
            baux.study(tasks=[bad_nan], arms=arms, rounds=2), out=tmp_path, quiet=True
        )

    bad_shp = baux.task.fn("shp", lambda x: np.zeros((len(x), 3)), [[-1, 1]] * 2)
    with pytest.raises(ValueError, match="expected"):
        baux.run(
            baux.study(tasks=[bad_shp], arms=arms, rounds=2), out=tmp_path, quiet=True
        )

    with pytest.raises(ValueError, match="cannot mix"):
        baux.study(tasks=[t_a, baux.task.tokagym()], arms=arms, rounds=2)


@pytest.mark.skipif(not HAS_RUST, reason="baux_rust extension unavailable")
def test_localplot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    t_a = baux.task.fn("dyn", lambda x: -np.sum(x**2, axis=-1), [[-1, 1]] * 2)
    arms = [baux.arm("rand", baux.zero() | baux.lhd(num_init=2), baseline=True)]
    s_a = baux.study(tasks=[t_a], arms=arms, rounds=3, reps=1)

    monkeypatch.setenv("BAUX_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("BUILD_WORKSPACE_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("BAUX_RUNNER_EXECUTABLE", str(tmp_path / "missing-runner"))
    res_plot = baux.run(s_a, plot=True, quiet=True)
    assert len(res_plot.plots) == 1 and Path(res_plot.plots[0]).is_file()
    local_hist = baux.history(limit=5, as_json=True)
    assert (
        local_hist is not None
        and isinstance(local_hist["runs"], list)
        and len(local_hist["runs"]) >= 1
    )
