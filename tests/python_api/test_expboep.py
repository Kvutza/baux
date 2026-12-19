"""Tests for BO-EP pretrain planning, kwargs lowering, and live IR execution."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import baux
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_boepplan() -> None:
    spec = baux.task.pretrain(
        model="mhc4",
        recipe="slowrun-gpt2-100m-v1",
        window=32_768,
        rounds=64,
        reps=3,
        device="metal",
        opt=baux.experiment.boep(
            lr=0.0025, ridge=0.05, mode="nystrom_left", pull="backprop"
        ),
    )
    res = baux.run(
        spec,
        plan=True,
        quiet=True,
        overrides=["opt.boep.mode=nystrom_polar", "opt.boep.decay=0.001"],
    )
    assert res.kind == "plan"
    assert "toml" not in res.frozen
    emitted = res.frozen["spec"]
    assert isinstance(emitted, dict)
    opt = emitted["optimizer"]
    assert isinstance(opt, dict)
    assert opt["algorithm"] == "boep"
    assert opt["mode"] == "nystrom_polar"
    assert opt["decay"] == pytest.approx(0.001)


def test_boepkwargs() -> None:
    from baux import bx
    from baux.experiment.boep_run import _trainkwargs

    spec = baux.task.pretrain(
        model="mhc4",
        recipe="fineweb-slowrun-100m-v1",
        window=32_768,
        rounds=16,
        reps=1,
        check_every=4,
        device="metal",
        opt=baux.experiment.boep(
            lr=0.0025,
            lr_embed=0.008,
            ridge=0.05,
            decay=0.01,
            momentum=0.85,
            mode="nystrom_polar",
            pull="kacz",
            kron_rank=16,
            skip_checks=True,
        ),
    )
    assert spec.opt.boep is not None
    kwargs = _trainkwargs(
        spec, spec.opt.boep, {"seed": 7, "out": Path("out/boep")}, ROOT
    )
    assert kwargs["preset"] == "fineweb_slowrun_100m_v1"
    assert kwargs["arch"] == "mhc4"
    assert kwargs["rounds"] == 16 and kwargs["seq_len"] == 32_768
    assert kwargs["check_interval"] == 4 and kwargs["save_interval"] == 512
    assert kwargs["pull"] == "kacz" and kwargs["kron_rank"] == 16
    assert kwargs["momentum"] == pytest.approx(0.85)
    assert kwargs["seed"] == 7
    assert kwargs["save_path"] == str(ROOT / "out" / "boep" / "checkpoint.safetensors")
    assert kwargs["skip_preflight"] is True
    assert kwargs["device"] == "metal"
    assert kwargs["mode"] == "nystrom_polar"
    assert kwargs["dtype"] == "bf16"
    assert callable(bx.fbt.train_boep)


def test_key(tmp_path: Path) -> None:
    from baux import bx

    key = baux.key()
    key1, key2 = baux.split(key, 2)
    ir_arena = bx.fbt.Arena

    def build(seedkey: bx.Key | None) -> str:
        return ir_arena.mhc(
            layers=1,
            d_model=16,
            q_heads=2,
            kv_heads=1,
            head_dim=8,
            ffn_width=32,
            experts=2,
            top_k=1,
            vocab=64,
            context=32,
            shortlist_k=0,
            device="cpu",
            dtype="f32",
            key=seedkey,
        ).digest()

    first = build(key1)
    assert first == build(key1)
    assert first != build(key2)
    assert build(None) != build(None)

    corpus = _minicorpus(tmp_path)

    def runjob(seedkey: bx.Key | None) -> float:
        return bx.fbt.train_boep(
            str(corpus),
            rounds=0,
            seq_len=32,
            device="cpu",
            dtype="f32",
            layers=1,
            width=16,
            q_heads=2,
            kv_heads=1,
            ff_dim=32,
            key=seedkey,
        )["initial_val"]

    assert runjob(key1) == runjob(key1)
    assert runjob(key1) != runjob(key2)
    assert runjob(None) != runjob(None)


def _writeptn(path: Path, vocab: int = 128, seqs: int = 4) -> None:
    n_tok = seqs * 4096
    idx = np.arange(n_tok, dtype=np.uint16)
    stream = ((idx % 8) * 7 + 3) % vocab
    header = struct.pack("<8sIIII", b"BAUXPTN1", vocab, 4096, seqs, 0)
    path.write_bytes(header + stream.tobytes())


def _minicorpus(tmp_path: Path) -> Path:
    corpus_dir = tmp_path / "mini_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    _writeptn(corpus_dir / "train.bauxptn", vocab=128, seqs=4)
    _writeptn(corpus_dir / "validation.bauxptn", vocab=128, seqs=4)
    return corpus_dir


def test_boepdense(tmp_path: Path) -> None:
    from baux import bx

    corpus_dir = _minicorpus(tmp_path)
    ckpt = tmp_path / "ckpt.safetensors"
    devs = ["cpu", "metal"] if sys.platform == "darwin" else ["cpu"]
    expected = {
        "initial_val",
        "final_val",
        "final_bpb",
        "final_four",
        "final_shuf",
        "ctx_gain",
        "attn_ko",
        "avg_step_wall_ms",
        "elapsed_secs",
        "plan_launches",
        "plan_scratch_bytes",
        "plan_trials",
        "plan_duplicates",
    }
    for dev in devs:
        res = bx.fbt.train_boep(
            str(corpus_dir),
            rounds=6,
            seq_len=32,
            check_interval=3,
            save_interval=6,
            lr=0.008,
            lr_embed=0.02,
            ridge=0.05,
            decay=0.0,
            momentum=0.9,
            seed=17,
            save_path=str(ckpt),
            device=dev,
            mode="equil_polar",
            dtype="bf16",
            layers=1,
            width=32,
            q_heads=2,
            kv_heads=1,
            ff_dim=64,
        )
        assert set(res.keys()) == expected
        assert all(np.isfinite(v) for v in res.values())
        assert res["final_val"] < res["initial_val"]
        assert ckpt.is_file()

    resumed = bx.fbt.train_boep(
        str(corpus_dir),
        arch="dense",
        rounds=0,
        seq_len=32,
        seed=99,
        load_path=str(ckpt),
        device="cpu",
        mode="nystrom_polar",
        dtype="f16",
        layers=1,
        width=32,
        q_heads=2,
        kv_heads=1,
        ff_dim=64,
    )
    assert np.isfinite(resumed["final_val"])


def test_boepmhc(tmp_path: Path) -> None:
    from baux import bx
    from baux.experiment.boep_run import _trainkwargs

    corpus_dir = _minicorpus(tmp_path)
    dev = "metal" if sys.platform == "darwin" else "cpu"
    mhc_res = bx.fbt.train_boep(
        str(corpus_dir),
        arch="mhc4",
        rounds=4,
        seq_len=64,
        check_interval=2,
        lr=0.02,
        lr_embed=0.05,
        ridge=0.01,
        decay=0.0,
        seed=23,
        device=dev,
        mode="nystrom_left",
        layers=1,
        width=64,
        q_heads=4,
        kv_heads=2,
        head_dim=16,
        ff_dim=64,
        experts=4,
        top_k=2,
        shortlist_k=8,
    )
    assert np.isfinite(mhc_res["moe_ko"])
    assert np.isfinite(mhc_res["final_val"])
    assert mhc_res["final_val"] < mhc_res["initial_val"]

    with pytest.raises(ValueError, match="32768"):
        baux.task.pretrain(
            model="mhc4",
            recipe=str(corpus_dir),
            window=4096,
            rounds=2,
            opt=baux.experiment.boep(arch="mhc4"),
        )

    spec = baux.task.pretrain(
        model="mhc4",
        recipe=str(corpus_dir),
        window=32_768,
        rounds=2,
        reps=1,
        check_every=2,
        device="cpu",
        opt=baux.experiment.boep(
            arch="mhc4",
            lr=0.02,
            lr_embed=0.05,
            mode="nystrom_left",
            dtype="f32",
        ),
    )
    assert spec.opt.boep is not None
    kw = _trainkwargs(
        spec, spec.opt.boep, {"seed": 23, "out": tmp_path / "run_out"}, tmp_path
    )
    assert kw["seq_len"] == 32_768

    bounds = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    for surr_kind in ("krig", "signed-coreset"):
        opt_obj = bx.optimizer.create_optimizer(
            bounds, surr_kind, k=4, num_init=4, seed=11
        )
        opt_obj, pts = opt_obj.ask(2)
        assert pts.shape == (2, 2)


def test_boepckpt(tmp_path: Path) -> None:
    from baux import bx

    corpus_dir = _minicorpus(tmp_path)
    store = tmp_path / "mgrckpts"

    def steprun(rounds: int, load_path: str | None) -> dict[str, float]:
        return bx.fbt.train_boep(
            str(corpus_dir),
            arch="dense",
            rounds=rounds,
            seq_len=32,
            save_interval=1,
            lr=0.008,
            lr_embed=0.02,
            ridge=0.05,
            decay=0.0,
            momentum=0.9,
            seed=17,
            save_path=str(store),
            load_path=load_path,
            device="cpu",
            mode="polar",
            dtype="f32",
            layers=1,
            width=32,
            q_heads=2,
            kv_heads=1,
            ff_dim=64,
        )

    first = steprun(2, None)
    assert (store / "1" / "arena.safetensors").is_file()
    assert (store / "2" / "manifest.json").is_file()
    resumed = steprun(4, str(store))

    # shortlist_k is an mhc4-only knob: dense must reject it, not ignore it.
    with pytest.raises(ValueError, match="shortlist_k"):
        bx.fbt.train_boep(
            str(corpus_dir),
            arch="dense",
            rounds=1,
            seq_len=32,
            seed=17,
            device="cpu",
            mode="polar",
            dtype="f32",
            layers=1,
            width=32,
            q_heads=2,
            kv_heads=1,
            ff_dim=64,
            shortlist_k=4,
        )
    assert abs(resumed["initial_val"] - first["final_val"]) < 1e-6
    assert (store / "4" / "arena.safetensors").is_file()


def test_boeprecipe(tmp_path: Path) -> None:
    """Whole-program recipe option flows through BoepOpts, frozen IR, and train_boep."""
    from baux import bx
    from baux.experiment.boep_run import _trainkwargs

    hist = str(tmp_path / "synth.jsonl")
    spec = baux.task.pretrain(
        model="dense",
        recipe="slowrun-gpt2-100m-v1",
        window=32_768,
        rounds=2,
        reps=1,
        device="cpu",
        opt=baux.experiment.boep(
            mode="equil_diag", dtype="f32", recipe="sink", history_path=hist
        ),
    )
    planned = baux.run(spec, plan=True, quiet=True)
    emitted = planned.frozen["spec"]
    assert isinstance(emitted, dict) and isinstance(emitted["optimizer"], dict)
    assert emitted["optimizer"]["recipe"] == "sink"
    assert emitted["optimizer"]["history-path"] == hist
    assert spec.opt.boep is not None
    kw = _trainkwargs(spec, spec.opt.boep, {"seed": 7, "out": None}, ROOT)
    assert kw["recipe"] == "sink" and kw["history_path"] == hist

    corpus = _minicorpus(tmp_path)

    def runrec(rec: str, hp: str | None = None) -> dict[str, float]:
        return bx.fbt.train_boep(
            str(corpus),
            arch="dense",
            rounds=1,
            seq_len=32,
            lr=0.008,
            lr_embed=0.02,
            ridge=0.05,
            decay=0.0,
            seed=17,
            device="cpu",
            mode="equil_diag",
            dtype="f32",
            recipe=rec,
            history_path=hp,
            layers=1,
            width=16,
            q_heads=2,
            kv_heads=1,
            ff_dim=32,
        )

    sep = runrec("separate")
    sink = runrec("sink")
    auto = runrec("auto", hist)
    assert sep["plan_launches"] >= sink["plan_launches"] > 0
    assert abs(sep["final_val"] - sink["final_val"]) < 1e-3
    assert abs(sep["final_val"] - auto["final_val"]) < 1e-3
    assert auto["plan_trials"] >= 1 and Path(hist).is_file()


def test_boepsecant() -> None:
    """Every BoepOpts knob including secant lowers into live kwargs and manifest IR."""
    from baux.experiment.boep_run import _trainkwargs
    from baux.experiment.lower_ir import _boepir

    recipe = baux.experiment.boep(
        arch="mhc4",
        mode="secant_spiked",
        pull="kacz",
        expert_opt="polar",
        embed_opt="adam",
        norm_opt="adam",
        dtype="f32",
        lr=0.003,
        lr_embed=0.009,
        ridge=0.04,
        decay=0.02,
        momentum=0.85,
        schedule="cosine",
        skip_batches=3,
        kron_rank=12,
        strip_width=8,
        polar_steps=3,
        tied_cap=1.5,
        ada_ns=True,
        kacz_iters=2,
        kacz_vel=0.3,
        metric_gs=True,
        secant=0.25,
        shortlist_k=4,
        keep_checkpoints=2,
        skip_checks=True,
        schedule_path="sched.json",
        recipe="sink",
        history_path="hist.jsonl",
    )
    spec = baux.task.pretrain(
        model="mhc4",
        recipe="slowrun-gpt2-100m-v1",
        window=32_768,
        rounds=1,
        reps=1,
        device="cpu",
        opt=recipe,
    )
    assert spec.opt.boep is not None
    kw = _trainkwargs(spec, spec.opt.boep, {"seed": 1, "out": Path("out")}, ROOT)
    ir = _boepir(recipe)
    assert kw["secant"] == pytest.approx(0.25)
    assert ir["secant"] == pytest.approx(0.25)
    assert kw["expert_opt"] == ir["expert-opt"] == "polar"
    assert kw["embed_opt"] == ir["embed-opt"] == "adam"
    assert kw["norm_opt"] == ir["norm-opt"] == "adam"
    assert kw["tied_cap"] == ir["tied-cap"] == pytest.approx(1.5)
    assert kw["ada_ns"] is True and ir["ada-ns"] is True
    assert kw["kacz_iters"] == ir["kacz-iters"] == 2
    assert kw["kacz_vel"] == ir["kacz-vel"] == pytest.approx(0.3)
    assert kw["metric_gs"] is True and ir["metric-gs"] is True
