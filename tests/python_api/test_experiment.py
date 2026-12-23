"""End-to-end tests for monoidal recipes, closed schemas, diffing, and studies."""

from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

import baux
import numpy as np
import pytest
from baux.experiment import (
    MANIFEST_SCHEMA,
    FlowModel,
    FlowWorkload,
    MatvecShape,
    MatvecWorkload,
    Recipe,
    ablate,
    active_arms,
    apply_overrides,
    flip_pval,
    gaussian,
    grid,
    holm_adjust,
    manifold_opts,
    morbo_opts,
    muon,
    single_state,
    study_diff,
    surrogate_opts,
)

ROOT = Path(__file__).resolve().parents[2]


def _sphere(x: np.ndarray) -> np.ndarray:
    return -np.sum(x**2, axis=-1)


def test_monoidlaw() -> None:
    a = baux.enn(k=8, num_samples=12) | gaussian(candidates=4)
    b = baux.ucb(beta=1.5) | surrogate_opts(fit_candidates=24)
    c = baux.tr_bounds(length_init=0.4) | surrogate_opts(y_scale=2.0)

    lhs = (a | b) | c
    rhs = a | (b | c)
    ident = Recipe()
    assert (ident | lhs).config == (lhs | ident).config == lhs.config == rhs.config
    assert lhs.surrogate is not None and rhs.surrogate is not None
    assert lhs.surrogate.fit_candidates == rhs.surrogate.fit_candidates == 24
    assert lhs.surrogate.y_scale == rhs.surrogate.y_scale == 2.0

    ir = baux.experiment.lower_opt(lhs, metal=True)
    assert ir["algorithm"] == "bayesian-search"
    assert ir["acquisition"] == "upper-confidence-bound"
    assert ir["beta"] == 1.5
    assert ir["candidates"] == 4
    surr = ir["surrogate"]
    tr = ir["trust-region"]
    assert isinstance(surr, dict) and isinstance(tr, dict)
    assert surr["neighbors"] == 8
    assert surr["fit-candidates"] == 24
    assert surr["y-scale"] == 2.0
    assert tr["initial"] == 0.4


def test_ablategrid() -> None:
    arms = ablate(
        "random",
        baux.zero() | baux.lhd(num_init=6) | gaussian(4),
        enn_ucb=baux.enn(k=10, num_samples=8) | baux.ucb(beta=1.0),
        enn_ts=baux.enn(k=10, num_samples=8) | baux.thompson(),
    )
    assert [a.name for a in arms] == ["random", "enn-ucb", "enn-ts"]
    assert arms[0].baseline is True
    assert all(a.opt.config.init.num_init == 6 for a in arms)

    g_arms = grid(
        baux.lhd(num_init=4),
        baseline="zero-r1",
        surr={"zero": baux.zero(), "enn": baux.enn(k=6, num_samples=4)},
        reg={"r1": Recipe(), "r4": baux.regions(4)},
    )
    assert len(g_arms) == 4
    assert [a.name for a in g_arms] == ["zero-r1", "zero-r4", "enn-r1", "enn-r4"]
    assert g_arms[0].baseline is True
    assert g_arms[3].factors == (("surr", "enn"), ("reg", "r4"))


def test_diffaudit() -> None:
    exp = baux.study(
        tasks=[baux.task.tokagym()],
        arms=ablate(
            "random",
            baux.zero() | gaussian(4),
            enn_ucb=baux.enn(k=10, num_samples=8) | baux.ucb(beta=2.0),
        ),
        rounds=20,
        reps=3,
    )
    d = study_diff(exp)
    assert not d.duplicates and not d.warnings
    enn_diff = next(e for e in d.entries if e.arm_id == "enn-ucb")
    changed_paths = {c.path for c in enn_diff.changes}
    assert "optimizer.acquisition" in changed_paths
    assert "optimizer.beta" in changed_paths

    res = baux.run(exp, diff=True, quiet=True)
    assert res.kind == "diff" and res.diff is not None


def test_diffguards() -> None:
    dup_study = baux.study(
        tasks=[baux.task.tokagym()],
        arms=[
            baux.arm("a", baux.zero() | gaussian(4), baseline=True),
            baux.arm("b", baux.zero() | gaussian(4)),
        ],
    )
    with pytest.raises(ValueError, match="duplicate lowered arms"):
        baux.run(dup_study, plan=True, quiet=True)

    py_confound = baux.study(
        tasks=[baux.task.fn("sphere", _sphere, [(-1.0, 1.0)] * 2)],
        arms=[
            baux.arm("a", baux.zero() | baux.lhd(num_init=4), baseline=True),
            baux.arm("b", baux.enn(k=4, num_samples=4) | baux.lhd(num_init=8)),
        ],
    )
    py_diff = study_diff(py_confound)
    assert any("num_init" in w for w in py_diff.entries[1].warnings)


def test_overrides() -> None:
    spec = baux.task.pretrain(
        model="mhc4",
        recipe="stack-v3-rust-go-v1",
        opt=baux.enn(k=10, num_samples=10) | gaussian(candidates=1),
        window=32_768,
        rounds=128,
    )
    with pytest.raises(ValueError, match="32768"):
        baux.task.pretrain(
            model="mhc4",
            recipe="stack-v3-rust-go-v1",
            opt=baux.enn(k=10, num_samples=10) | gaussian(candidates=1),
            window=4096,
            rounds=128,
        )
    updated = apply_overrides(
        spec,
        [
            "rounds=256",
            "window=65_536",
            "trace=true",
            "opt.candidates=4",
            "opt.surrogate.epistemic_scale=0.125",
        ],
    )
    assert isinstance(updated, baux.experiment.PretrainSpec)
    assert updated.rounds == 256 and updated.window == 65536 and updated.trace is True
    assert updated.opt.candidates == 4 and updated.opt.surrogate is not None
    assert updated.opt.surrogate.epistemic_scale == 0.125

    with pytest.raises(ValueError, match="did you mean 'rounds'"):
        apply_overrides(spec, ["rounsd=10"])


def test_lowerstudy() -> None:
    exp = baux.study(
        tasks=[
            baux.task.tokagym(),
            baux.task.oceananigans("kelvin-helmholtz", grid=(32, 1, 32), steps=10),
        ],
        arms=[
            baux.arm("rand", baux.zero() | gaussian(4), baseline=True),
            baux.arm("ssbo", baux.enn(k=6, num_samples=None) | single_state()),
            baux.arm(
                "r4",
                baux.enn(k=10, num_samples=5)
                | baux.thompson()
                | baux.regions(4)
                | morbo_opts(regions=4, alpha=0.05)
                | manifold_opts(scale_x=True, stiefel_rank=2),
            ),
        ],
        rounds=20,
        reps=4,
        device="cpu",
        rungs=[10, 20],
        seed=9,
    )
    frozen = exp.freeze()
    assert frozen["schema"] == MANIFEST_SCHEMA
    assert isinstance(frozen["digest"], str) and len(frozen["digest"]) == 64
    assert frozen["kind"] == "study"
    study_ir = frozen["study"]
    assert isinstance(study_ir, dict)
    assert study_ir["is_multi"] is True and study_ir["rungs"] == [10, 20]
    assert study_ir["seed"] == 9 and isinstance(study_ir["cells"], list)
    assert len(study_ir["cells"]) == 6

    cells = {c["cell_id"]: c for c in study_ir["cells"]}
    r4_cell = cells["tokamak-tokagym__r4"]
    assert r4_cell["value"]["morbo"]["regions"] == 4
    assert r4_cell["value"]["manifold"]["stiefel-rank"] == 2

    sliced = exp.filter(arms=["ssbo"], tasks=["oceananigans"])
    assert len(sliced.tasks) == 1 and [a.name for a in sliced.arms] == ["rand", "ssbo"]


def test_hardcamlschema() -> None:
    mv = MatvecWorkload(
        shapes=(MatvecShape(rows=16, cols=64),),
        banks=(2,),
        queues=(4,),
        samples=8,
        ready_periods=(1,),
        ready_cycles=(1,),
        initial_stalls=(0,),
        load_gaps=(0,),
    )
    hc = baux.task.hardcaml(
        "hardcaml-matvec",
        seeds=[1, 2],
        budgets=[16],
        methods=["enn"],
        bits=[8],
        lanes=[4],
        pipelines=[True],
        target_seeds=[0],
        inner_evaluations=8,
        cycle_budget=1024,
        inner=baux.enn(k=6, num_samples=4),
        outer=baux.enn(k=6, num_samples=4),
        matrix=mv,
    )
    ir = hc.freeze()
    assert ir["schema"] == MANIFEST_SCHEMA
    spec_ir = ir["spec"]
    assert isinstance(spec_ir, dict)
    assert spec_ir["matrix"]["shapes"] == [{"rows": 16, "cols": 64}]

    with pytest.raises(ValueError, match="FlowModel"):
        FlowModel(levels=3, steps=4, width=16, depth=2, heads=4, expansion=2)

    fw = FlowWorkload(
        models=(FlowModel(levels=4, steps=4, width=16, depth=2, heads=4, expansion=2),),
        banks=(2,),
        queues=(2,),
        samples=4,
    )
    assert fw.models[0].width == 16


def test_pretrainparity() -> None:
    ref = tomllib.loads(
        (ROOT / "tests" / "fixtures" / "pretrain.toml").read_text(encoding="utf-8")
    )
    spec = baux.task.pretrain(
        model="mhc4",
        recipe="stack-v3-rust-go-v1",
        window=1_048_576,
        rounds=1000,
        target_ms=1000,
        check_every=25,
        stage_samples=3,
        opt=(
            baux.enn(k=10, num_samples=10)
            | baux.thompson()
            | baux.tr_bounds(length_init=0.02, length_min=0.01, length_max=0.2)
            | gaussian(candidates=1, arms=1)
            | surrogate_opts(
                fit_candidates=30,
                epistemic_scale=0.05,
                aleatoric_scale=0.05,
                y_scale=1.0,
                neighbor_rule="fixed",
            )
        ),
    )
    emitted = spec.freeze()["spec"]
    assert isinstance(emitted, dict)
    for key in (
        "version",
        "model",
        "recipe",
        "window-tokens",
        "rounds",
        "check-interval",
        "stage-samples",
        "optimizer",
    ):
        assert emitted[key] == ref[key]

    muon_spec = baux.task.pretrain("mhc4", "stack-v3-rust-go-v1", muon())
    muon_emitted = muon_spec.freeze()["spec"]
    assert isinstance(muon_emitted, dict)
    assert muon_emitted["optimizer"] == {"algorithm": "muon"}
    muon_vs_spec = baux.task.pretrain(
        "mhc4", "stack-v3-rust-go-v1", baux.experiment.muon_vs()
    )
    muon_vs_emitted = muon_vs_spec.freeze()["spec"]
    assert isinstance(muon_vs_emitted, dict)
    assert muon_vs_emitted["optimizer"] == {"algorithm": "muon-vs"}


def test_pairedstats() -> None:
    assert abs(flip_pval([1.0, 2.0, 3.0, 4.0]) - 0.125) < 1e-12
    assert flip_pval([0.0, 0.0, 0.0]) == 1.0
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_pruning() -> None:
    report = baux.experiment.paired_report(
        "toy",
        2,
        [
            ("base", "base", True, {0: [1.0, 0.2], 1: [1.0, 0.2], 2: [1.0, 0.2]}),
            ("worse", "worse", False, {0: [1.0, 0.9], 1: [1.0, 0.91], 2: [1.0, 0.89]}),
            ("better", "better", False, {0: [1.0, 0.1], 1: [1.0, 0.1], 2: [1.0, 0.1]}),
        ],
    )
    kept = active_arms(report)
    assert {"base", "better", "worse"} <= set(kept)


def test_evalscripts() -> None:
    """Every authored Python experiment script in evals/python freezes cleanly."""
    specs = [
        ("boep_1m.py", "SPEC"),
        ("eval_regions.py", "STUDY"),
        ("fuse.py", "STUDY"),
        ("mhc4_1m.py", "MHC4_1M"),
        ("ocean_1m.py", "STUDY"),
        ("ocean_kh.py", "STUDY"),
        ("suite_b.py", "STUDY"),
        ("tokagym.py", "STUDY"),
        ("torax_tcv.py", "STUDY"),
    ]
    eval_dir = ROOT / "evals" / "python"
    for filename, attr in specs:
        path = eval_dir / filename
        assert path.is_file(), f"missing {path}"
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        assert mod_spec is not None and mod_spec.loader is not None
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        exp = getattr(module, attr)
        frozen = exp.freeze()
        assert frozen["schema"] == MANIFEST_SCHEMA and len(frozen["digest"]) == 64
        if isinstance(exp, baux.experiment.StudySpec):
            diff = exp.diff()
            assert not diff.duplicates, f"{filename}: duplicate arms {diff.duplicates}"
        elif isinstance(exp, baux.experiment.PretrainSpec):
            parsed = frozen["spec"]
            assert isinstance(parsed, dict)
            assert parsed["version"] == 4 and parsed["experiment"] == "pretrain"
            assert parsed["window-tokens"] >= 32_768
