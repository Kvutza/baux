"""Tests for the Optax-modeled composable pretraining optimizer API."""

from __future__ import annotations

import importlib.util
import math
import sys
from typing import Any, cast

import baux
import pytest
from baux import train as tr

from tests.python_api.fbtcases import denseone, mhcmodel, pattern

_HAS_RUST = importlib.util.find_spec("baux.bx") is not None


def test_chain() -> None:
    """Composable `chain`, `partition`, and `|` build validated `OptSpec` values."""
    base = tr.chain(
        tr.kacz(rows=16, vel=0.25),
        tr.partition(
            trunk=tr.chain(tr.diag_equil(), tr.block_polar(rank=4, width=8)),
            experts=tr.chain(tr.diag_equil(), tr.block_polar(rank=4, width=8)),
            embed=tr.row_norm(),
            norms=tr.vec_norm(),
        ),
        tr.momentum(0.92, metric_gs=True),
        tr.weight_decay(0.02),
        tr.scale_lr(0.003, embed=0.009),
        tr.cosine_decay(),
    )
    assert isinstance(base, tr.OptSpec)
    assert isinstance(base.credit, tr.Kacz) and base.credit.vel == pytest.approx(0.25)
    assert base.groups.trunk.kind == "block_polar"
    assert base.lr == pytest.approx(0.003) and base.lr_embed == pytest.approx(0.009)
    assert base.momentum == pytest.approx(0.92) and base.metric_gs is True
    assert base.schedule.kind == "cosine"

    piped = base | tr.eki(rows=32) | tr.warmup_decay() | tr.weight_decay(0.0)
    assert isinstance(piped.credit, tr.Eki) and piped.credit.rows == 32
    assert piped.schedule.kind == "wsd" and piped.decay == 0.0
    assert isinstance(base.credit, tr.Kacz)
    leading = tr.kacz(rows=24) | tr.muon_moe()
    assert isinstance(leading.credit, tr.Kacz) and leading.credit.rows == 24

    with pytest.raises(ValueError, match="partition"):
        tr.chain(tr.momentum(0.9))
    with pytest.raises(TypeError, match="SpectralTx"):
        tr.MatrixTx(cast("Any", "polar"))
    with pytest.raises(ValueError, match="cap"):
        tr.tied_lmo(0.0)
    with pytest.raises(ValueError, match="batched MoE experts"):
        tr.partition(
            trunk=tr.chain(tr.nystrom_left(), tr.polar()),
            experts=tr.chain(tr.nystrom_left(), tr.polar()),
            embed=tr.adam(),
            norms=tr.adam(),
        )


def test_noauto() -> None:
    """Explicit named presets emit zero `auto` strings and reject arch mismatches."""
    moe_presets = (
        (tr.muon_moe(), ("polar", "identity", "polar", "adam", "adam")),
        (
            tr.block_moe(),
            ("block_polar", "diag_equil", "block_polar", "row_norm", "vec_norm"),
        ),
        (tr.equil_moe(), ("polar", "rms_equil", "polar", "adam", "adam")),
        (tr.nystrom_moe(), ("polar", "nystrom_left", "col_scale", "adam", "adam")),
        (
            tr.spiked_moe(),
            ("spiked_polar", "rms_equil", "spiked_polar", "adam", "adam"),
        ),
    )
    for opt, expected in moe_presets:
        wire = tr.encode_opt(opt, arch="moe")
        assert "auto" not in str(wire)
        groups = wire["groups"]
        assert isinstance(groups, dict)
        assert (
            groups["trunk"]["spectral"]["kind"],
            groups["trunk"]["metric"]["kind"],
            groups["experts"]["spectral"]["kind"],
            groups["embed"]["kind"],
            groups["norms"]["kind"],
        ) == expected
        with pytest.raises(ValueError, match="experts"):
            tr.encode_opt(opt, arch="dense")

    for opt in (
        tr.muon_dense(),
        tr.block_dense(),
        tr.equil_dense(),
        tr.nystrom_dense(),
    ):
        wire = tr.encode_opt(opt, arch="dense")
        assert "auto" not in str(wire)
        with pytest.raises(ValueError, match="explicit experts"):
            tr.encode_opt(opt, arch="moe")

    with pytest.raises(ValueError, match="eki"):
        tr.encode_opt(tr.muon_dense() | tr.eki(), arch="dense")


def test_allmodes() -> None:
    """All 11 matrix transforms lower onto the 4-family orthogonal stage algebra."""
    all_tx = (
        (tr.polar(), "polar", "identity"),
        (tr.chain(tr.rms_equil(), tr.polar()), "polar", "rms_equil"),
        (tr.chain(tr.rms_equil(), tr.spec_norm()), "spec_norm", "rms_equil"),
        (tr.col_scale(), "col_scale", "identity"),
        (tr.chain(tr.nystrom_both(), tr.polar()), "polar", "nystrom_both"),
        (tr.chain(tr.nystrom_both(), tr.spec_norm()), "spec_norm", "nystrom_both"),
        (tr.chain(tr.nystrom_left(), tr.polar()), "polar", "nystrom_left"),
        (tr.spiked_polar(rank=8), "spiked_polar", "identity"),
        (
            tr.chain(
                tr.secant(0.9, alpha=0.25),
                tr.rms_equil(),
                tr.spiked_polar(bulk="cut"),
            ),
            "spiked_polar",
            "rms_equil",
        ),
        (tr.hadamard_polar(width=16), "hadamard_polar", "identity"),
        (
            tr.chain(tr.diag_equil(), tr.block_polar(rank=4, width=8)),
            "block_polar",
            "diag_equil",
        ),
    )
    assert len(all_tx) == 11
    for mat, exp_spec, exp_met in all_tx:
        spec = tr.chain(
            tr.partition(trunk=mat, embed=tr.col_scale(), norms=tr.gated_norm())
        )
        wire = tr.encode_opt(spec, arch="dense")
        groups = wire["groups"]
        assert isinstance(groups, dict)
        trunk = groups["trunk"]
        assert isinstance(trunk, dict)
        assert trunk["spectral"]["kind"] == exp_spec
        assert trunk["metric"]["kind"] == exp_met


def test_families() -> None:
    """4-family stage algebra validates valid compositions and rejects invalid ones."""
    # All 4 spectral families + orthogonal stages + unified adam() head.
    opt = tr.chain(
        tr.kacz(rows=16, vel=0.1),
        tr.partition(
            trunk=tr.chain(
                tr.secant(0.9, alpha=0.25),
                tr.rms_equil(0.9),
                tr.block_polar(rank=4, width=8),
                tr.tangent_proj(),
                tr.weight_decay(0.02),
                tr.scale_lr(0.004),
            ),
            experts=tr.chain(
                tr.mona(0.9, smooth=0.5),
                tr.diag_equil(),
                tr.polar(steps=3),
                tr.ada_scale(0.9),
                tr.scale_lr(0.002),
            ),
            embed=tr.chain(tr.adam(), tr.scale_lr(0.01), tr.weight_decay(0.01)),
            norms=tr.chain(tr.adam(), tr.scale_lr(0.005)),
        ),
        tr.step_guard(beta=0.95, spike=6.0, floor=0.1),
        tr.prox_clamp(gamma=0.5, gp=4.0, tau=0.2),
        tr.cosine_decay(),
    )
    assert opt.group_lrs() == pytest.approx((0.004, 0.002, 0.01, 0.005))
    wire = tr.encode_opt(opt, arch="moe")
    assert wire["guard"] == {"beta": 0.95, "spike": 6.0, "floor": 0.1}
    assert wire["prox"] == {"kind": "clamp", "gamma": 0.5, "gp": 4.0, "tau": 0.2}
    groups = wire["groups"]
    assert isinstance(groups, dict)
    assert groups["trunk"]["mom"] == {
        "kind": "secant",
        "beta": 0.9,
        "alpha": 0.25,
    }
    assert groups["experts"]["mom"] == {
        "kind": "mona",
        "beta": 0.9,
        "smooth": 0.5,
    }

    # Conflicting metrics, duplicate spectrals, invalid stage pairings fail fast.
    with pytest.raises(ValueError, match="conflicting metrics"):
        tr.chain(tr.rms_equil(), tr.diag_equil(), tr.polar())
    with pytest.raises(ValueError, match="duplicate spectral"):
        tr.chain(tr.polar(), tr.block_polar())
    with pytest.raises(ValueError, match="col_scale"):
        tr.chain(tr.rms_equil(), tr.col_scale())
    with pytest.raises(ValueError, match="col_scale"):
        tr.chain(tr.col_scale(), tr.ada_scale())
    with pytest.raises(ValueError, match="ada_scale"):
        tr.chain(tr.block_polar(), tr.ada_scale())
    with pytest.raises(ValueError, match="ada_scale"):
        tr.chain(tr.spec_norm(), tr.ada_scale())
    with pytest.raises(ValueError, match="batched MoE experts"):
        tr.partition(
            trunk=tr.chain(tr.nystrom_left(rank=4), tr.block_polar()),
            experts=tr.chain(tr.nystrom_left(rank=4), tr.block_polar()),
            embed=tr.adam(),
            norms=tr.adam(),
        )
    with pytest.raises(ValueError, match="batched MoE experts"):
        tr.partition(
            trunk=tr.chain(tr.nystrom_both(rank=4), tr.polar()),
            experts=tr.chain(tr.nystrom_both(rank=4), tr.polar()),
            embed=tr.adam(),
            norms=tr.adam(),
        )


@pytest.mark.skipif(not _HAS_RUST, reason="bx extension unavailable")
def test_mhcgroups() -> None:
    """Explicit `OptSpec` executes cleanly on sparse MoE+mHC presets and credit."""
    model = mhcmodel()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    comp = tr.CompileConfig(dtype="f32", recipe="fuse")
    dev = "metal" if sys.platform == "darwin" else "cpu"

    for opt, expected in (
        (tr.muon_moe(0.02, 0.05, decay=0.0), ("polar", "polar", "adam", "adam")),
        (
            tr.block_moe(0.02, 0.05, decay=0.0),
            ("block_polar", "block_polar", "row_norm", "vec_norm"),
        ),
        (
            tr.equil_moe(0.02, 0.05, decay=0.0),
            ("equil_polar", "equil_polar", "adam", "adam"),
        ),
        (
            tr.nystrom_moe(0.02, 0.05, decay=0.0),
            ("nystrom_left", "col_scale", "adam", "adam"),
        ),
    ):
        s0 = tr.init(model, opt, comp, key=baux.key(7), steps=8, device=dev)
        assert s0.group_policy == expected
        l0 = tr.loss(s0, toks, lbls)
        s1, met = tr.step(s0, toks, lbls)
        l1 = tr.loss(s1, toks, lbls)
        assert math.isfinite(met.loss) and l1 < l0

    het1 = tr.chain(
        tr.partition(
            trunk=tr.chain(tr.nystrom_left(rank=4), tr.polar(steps=5)),
            experts=tr.polar(steps=1),
            embed=tr.adam(),
            norms=tr.adam(),
        ),
        tr.scale_lr(0.02, embed=0.05),
        tr.weight_decay(0.0),
    )
    het5 = het1 | tr.partition(
        trunk=tr.chain(tr.nystrom_left(rank=4), tr.polar(steps=5)),
        experts=tr.polar(steps=5),
        embed=tr.adam(),
        norms=tr.adam(),
    )
    d1 = tr.digest(
        tr.step(tr.init(model, het1, comp, seed=11, steps=8, device=dev), toks, lbls)[0]
    )
    d5 = tr.digest(
        tr.step(tr.init(model, het5, comp, seed=11, steps=8, device=dev), toks, lbls)[0]
    )
    assert d1 != d5

    s_kz = tr.init(
        model,
        tr.block_moe(0.02, 0.05, decay=0.0) | tr.kacz(rows=16),
        comp,
        seed=13,
        steps=8,
        device=dev,
    )
    assert s_kz.credit_policy.wt_gemms == 0
    assert s_kz.credit_policy.zero_wt_coverage == pytest.approx(1.0)

    s_nat = tr.init(
        model,
        tr.block_moe(0.02, 0.05, decay=0.0) | tr.eki(rows=16),
        comp,
        seed=13,
        steps=8,
        device=dev,
    )
    assert s_nat.credit_policy.wt_gemms == 0
    assert s_nat.credit_policy.deriv_kernels == 0
    assert s_nat.credit_policy.zero_deriv_coverage == pytest.approx(1.0)


@pytest.mark.skipif(not _HAS_RUST, reason="bx extension unavailable")
def test_denseapi() -> None:
    """Explicit `OptSpec` works through `baux.train.init` and `baux.init` on dense."""
    model = denseone()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    comp = tr.CompileConfig(dtype="f32", recipe="fuse")
    dev = "metal" if sys.platform == "darwin" else "cpu"

    opt = tr.block_dense(0.02, 0.05, decay=0.0) | tr.kacz(rows=16)
    s0 = tr.init(model, opt, comp, seed=17, seq_len=64, steps=8, device=dev)
    assert s0.group_policy == ("block_polar", "block_polar", "row_norm", "vec_norm")
    assert s0.credit_policy.wt_gemms == 0
    l0 = tr.loss(s0, toks, lbls)
    s1, _ = tr.step(s0, toks, lbls)
    assert tr.loss(s1, toks, lbls) < l0

    s_top = baux.init(
        model, tr.muon_dense(0.02, 0.05, decay=0.0), seed=17, seq_len=64, device=dev
    )
    assert s_top.group_policy == ("polar", "polar", "col_scale", "gated")


@pytest.mark.skipif(not _HAS_RUST, reason="bx extension unavailable")
def test_expopt() -> None:
    """`baux.experiment.boep(opt_spec=...)` lowers cleanly and rejects mixed APIs."""
    from pathlib import Path

    from baux import bx
    from baux.experiment.boep_run import _trainkwargs

    opt = tr.block_moe() | tr.kacz(rows=16)
    spec = baux.task.pretrain(
        model="mhc4",
        recipe="slowrun-gpt2-100m-v1",
        window=32_768,
        rounds=8,
        reps=1,
        device="metal",
        opt=baux.experiment.boep(opt_spec=opt, dtype="bf16", recipe="fuse"),
    )
    res = baux.run(spec, plan=True, quiet=True)
    frozen_spec = res.frozen["spec"]
    assert isinstance(frozen_spec, dict)
    emitted = frozen_spec["optimizer"]
    assert isinstance(emitted, dict)
    assert "opt-spec" in emitted
    assert "auto" not in str(emitted["opt-spec"])
    assert spec.opt.boep is not None
    kw = _trainkwargs(spec, spec.opt.boep, {"seed": 3}, Path("."))
    assert "opt_spec" in kw and "mode" not in kw

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        bx.train.Arena.mhc(
            layers=1,
            d_model=16,
            q_heads=2,
            kv_heads=1,
            head_dim=8,
            ffn_width=16,
            experts=2,
            top_k=1,
            vocab=64,
            context=32,
            shortlist_k=0,
            device="cpu",
            dtype="f32",
            opt_spec=tr.encode_opt(tr.muon_moe(), arch="moe"),
            mode="polar",
        )

    bad_wire = tr.encode_opt(tr.muon_moe(), arch="moe")
    bad_groups = bad_wire["groups"]
    assert isinstance(bad_groups, dict)
    bad_groups["trunk"] = {"kind": "polar", "width": 16}
    with pytest.raises(ValueError, match="unexpected key 'width'"):
        bx.train.Arena.mhc(
            layers=1,
            d_model=16,
            q_heads=2,
            kv_heads=1,
            head_dim=8,
            ffn_width=16,
            experts=2,
            top_k=1,
            vocab=64,
            context=32,
            shortlist_k=0,
            device="cpu",
            dtype="f32",
            opt_spec=bad_wire,
        )

    leg_spec, leg_comp = tr.from_legacy(tr.boep(), arch="moe")
    assert leg_spec.groups.trunk.kind == "nystrom_left"
    assert leg_spec.groups.experts is not None
    assert leg_spec.groups.experts.kind == "col_scale"
    assert leg_comp.dtype == "bf16"


@pytest.mark.skipif(not _HAS_RUST, reason="bx extension unavailable")
def test_novels() -> None:
    """Novel orthogonal stage compositions execute and report exact `stage_policy`."""
    model = mhcmodel()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    comp = tr.CompileConfig(dtype="f32", recipe="fuse")
    dev = "metal" if sys.platform == "darwin" else "cpu"

    cases = (
        (
            tr.chain(
                tr.partition(
                    trunk=tr.chain(tr.rms_equil(0.9), tr.block_polar(rank=4, width=8)),
                    experts=tr.chain(
                        tr.rms_equil(0.9), tr.block_polar(rank=4, width=8)
                    ),
                    embed=tr.adam(),
                    norms=tr.adam(),
                ),
                tr.scale_lr(0.02, embed=0.05),
                tr.weight_decay(0.0),
            ),
            ("momentum", "rms_equil", "block_polar"),
        ),
        (
            tr.chain(
                tr.partition(
                    trunk=tr.chain(
                        tr.secant(0.9, alpha=0.25),
                        tr.diag_equil(),
                        tr.block_polar(rank=4, width=8),
                    ),
                    experts=tr.chain(tr.diag_equil(), tr.block_polar(rank=4, width=8)),
                    embed=tr.adam(),
                    norms=tr.adam(),
                ),
                tr.scale_lr(0.02, embed=0.05),
                tr.weight_decay(0.0),
            ),
            ("secant", "diag_equil", "block_polar"),
        ),
        (
            tr.chain(
                tr.partition(
                    trunk=tr.chain(tr.mona(0.9, smooth=0.5), tr.polar(steps=3)),
                    experts=tr.chain(tr.mona(0.9, smooth=0.5), tr.polar(steps=3)),
                    embed=tr.adam(),
                    norms=tr.adam(),
                ),
                tr.scale_lr(0.02, embed=0.05),
                tr.weight_decay(0.0),
            ),
            ("mona", "identity", "polar"),
        ),
        (
            tr.chain(
                tr.partition(
                    trunk=tr.chain(tr.diag_equil(), tr.polar(steps=3)),
                    experts=tr.chain(tr.diag_equil(), tr.polar(steps=3)),
                    embed=tr.adam(),
                    norms=tr.adam(),
                ),
                tr.scale_lr(0.02, embed=0.05),
                tr.weight_decay(0.0),
            ),
            ("momentum", "diag_equil", "polar"),
        ),
    )
    digests = []
    for opt, want_trunk in cases:
        s0 = tr.init(model, opt, comp, seed=19, steps=8, device=dev)
        sp = s0.stage_policy
        assert isinstance(sp, tr.StagePolicy)
        assert (sp.trunk.mom, sp.trunk.metric, sp.trunk.spectral) == want_trunk
        l0 = tr.loss(s0, toks, lbls)
        s1, met = tr.step(s0, toks, lbls)
        assert math.isfinite(met.loss) and tr.loss(s1, toks, lbls) < l0
        digests.append(tr.digest(s1))
    assert len(set(digests)) == len(digests)


@pytest.mark.skipif(not _HAS_RUST, reason="bx extension unavailable")
def test_grouplrs() -> None:
    """Per-group LRs inside `partition(...)` are honored and zero LR freezes a group."""
    model = mhcmodel()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    comp = tr.CompileConfig(dtype="f32", recipe="fuse")

    def run_lrs(
        lrs: tuple[float, float, float, float],
        *,
        poly_heads: bool = False,
    ) -> tuple[str, str]:
        emb = tr.row_norm() if poly_heads else tr.adam()
        nrm = tr.vec_norm() if poly_heads else tr.adam()
        opt = tr.chain(
            tr.partition(
                trunk=tr.chain(
                    tr.diag_equil(),
                    tr.block_polar(rank=4, width=8),
                    tr.scale_lr(lrs[0]),
                ),
                experts=tr.chain(
                    tr.diag_equil(),
                    tr.block_polar(rank=4, width=8),
                    tr.scale_lr(lrs[1]),
                ),
                embed=tr.chain(emb, tr.scale_lr(lrs[2])),
                norms=tr.chain(nrm, tr.scale_lr(lrs[3])),
            ),
            tr.weight_decay(0.0),
        )
        s0 = tr.init(model, opt, comp, seed=29, steps=8, device="cpu")
        d0 = tr.digest(s0)
        s1, met = tr.step(s0, toks, lbls)
        assert math.isfinite(met.loss)
        return d0, tr.digest(s1)

    for poly_heads in (False, True):
        # All zero LRs -> bit-identical weights after step.
        d0, d_zero = run_lrs((0.0, 0.0, 0.0, 0.0), poly_heads=poly_heads)
        assert d_zero == d0
        # Enabling each individual group LR moves weights uniquely.
        d_tr = run_lrs((0.02, 0.0, 0.0, 0.0), poly_heads=poly_heads)[1]
        d_ex = run_lrs((0.0, 0.02, 0.0, 0.0), poly_heads=poly_heads)[1]
        d_em = run_lrs((0.0, 0.0, 0.02, 0.0), poly_heads=poly_heads)[1]
        d_nm = run_lrs((0.0, 0.0, 0.0, 0.02), poly_heads=poly_heads)[1]
        assert len({d0, d_tr, d_ex, d_em, d_nm}) == 5


@pytest.mark.skipif(not _HAS_RUST, reason="bx extension unavailable")
def test_policies() -> None:
    """Exposed `step_guard` and `prox_clamp` / `no_prox` wire through `OptSpec`."""
    model = mhcmodel()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    comp = tr.CompileConfig(dtype="f32", recipe="fuse")

    opt = (
        tr.block_moe(0.02, 0.05, decay=0.0)
        | tr.step_guard(beta=0.95, spike=6.0, floor=0.1)
        | tr.prox_clamp(gamma=0.5, gp=4.0, tau=0.2)
    )
    s0 = tr.init(model, opt, comp, seed=31, steps=8, device="cpu")
    assert s0.stage_policy.prox.kind == "clamp"
    assert s0.stage_policy.guard.spike == pytest.approx(6.0)
    _, met = tr.step(s0, toks, lbls)
    assert math.isfinite(met.loss)

    opt_np = opt | tr.no_prox()
    s_np = tr.init(model, opt_np, comp, seed=31, steps=8, device="cpu")
    assert s_np.stage_policy.prox.kind == "none"


@pytest.mark.skipif(not _HAS_RUST, reason="bx extension unavailable")
def test_credit32k() -> None:
    """32k + `bf16` + `fuse` `credit_policy` reports zero `unknown` entries."""
    dev = "metal" if sys.platform == "darwin" else "cpu"
    model = tr.Transformer(
        layers=1,
        width=64,
        q_heads=2,
        kv_heads=1,
        vocab=4096,
        context=32_768,
        residual=tr.MhcResidual(),
        attention=tr.LocalWindowAttn(chunk_rows=32_768),
        ffn=tr.SharedMoe(experts=4, top_k=2, width=64),
        readout=tr.FullSoftmax(),
    )
    comp = tr.CompileConfig(dtype="bf16", recipe="fuse")
    base = tr.block_moe(0.0025, 0.008)
    for credit, want_ro in (
        (tr.backprop(), "backprop"),
        (tr.kacz(rows=16), "kacz"),
        (tr.eki(rows=16), "eki"),
    ):
        st = tr.init(model, base | credit, comp, seed=7, steps=4, device=dev)
        cp = st.credit_policy
        fields = (
            cp.qkv,
            cp.out,
            cp.shared,
            cp.router,
            cp.routed_moe,
            cp.readout,
            cp.attention,
            cp.swiglu,
            cp.norms,
            cp.mhc_site,
        )
        assert "unknown" not in fields, f"{credit}: {cp}"
        assert cp.readout == want_ro
        if want_ro != "backprop":
            assert cp.wt_gemms == 0
            assert cp.zero_wt_coverage == pytest.approx(1.0)


@pytest.mark.skipif(not _HAS_RUST, reason="bx extension unavailable")
def test_modelapi() -> None:
    """Composable `Transformer` + `Indexer` API rejects unsupported combos cleanly."""
    d_m = tr.dense()
    r_m = tr.research()
    assert isinstance(d_m.residual, tr.Residual)
    assert isinstance(d_m.attention, tr.CausalAttn)
    assert isinstance(d_m.ffn, tr.SwiGlu)
    assert isinstance(r_m.residual, tr.MhcResidual)
    assert isinstance(r_m.attention, tr.SparseAttn)
    assert isinstance(r_m.attention.indexer, tr.Pisa)
    assert isinstance(r_m.ffn, tr.SharedMoe)
    assert r_m.layer_order == (0, 1, 2, 1, 2, 3, 4)

    # `Dosa` indexer explicitly raises NotImplementedError on bomhc (no silent swap).
    dosa_m = tr.Transformer(
        layers=1,
        width=32,
        q_heads=2,
        kv_heads=1,
        vocab=64,
        context=32,
        residual=tr.MhcResidual(),
        attention=tr.SparseAttn(indexer=tr.Dosa(), block_size=16, top_k=2),
        ffn=tr.SharedMoe(experts=2, top_k=1, width=32),
        readout=tr.FullSoftmax(),
    )
    with pytest.raises(NotImplementedError, match="dosa_topk"):
        tr.init(
            dosa_m,
            tr.muon_moe(),
            tr.CompileConfig(dtype="f32", recipe="fuse"),
            seed=1,
            steps=2,
            device="cpu",
        )


@pytest.mark.skipif(not _HAS_RUST, reason="bx extension unavailable")
def test_pisair() -> None:
    """Native IR PISA matches CPU and Metal 4 across credit modes."""
    toks, lbls = pattern(seq_len=128, vocab=64, period=11)
    pisa_m = tr.Transformer(
        layers=1,
        width=32,
        q_heads=2,
        kv_heads=1,
        vocab=64,
        context=128,
        residual=tr.MhcResidual(),
        attention=tr.PisaAttn(block_size=8, top_k=2),
        ffn=tr.SharedMoe(experts=2, top_k=1, width=32),
        readout=tr.FullSoftmax(),
    )
    local_m = tr.Transformer(
        layers=1,
        width=32,
        q_heads=2,
        kv_heads=1,
        vocab=64,
        context=128,
        residual=tr.MhcResidual(),
        attention=tr.LocalWindowAttn(block_size=8, top_k=2),
        ffn=tr.SharedMoe(experts=2, top_k=1, width=32),
        readout=tr.FullSoftmax(),
    )
    comp = tr.CompileConfig(dtype="f32", recipe="fuse")
    base = tr.block_moe(0.02, 0.05, decay=0.0)
    sc_p = tr.init(pisa_m, base, comp, seed=23, steps=4, device="cpu")
    sc_l = tr.init(local_m, base, comp, seed=23, steps=4, device="cpu")
    assert abs(tr.loss(sc_p, toks, lbls) - tr.loss(sc_l, toks, lbls)) > 1e-6

    if sys.platform == "darwin":
        for credit in (tr.backprop(), tr.kacz(rows=8), tr.eki(rows=8)):
            opt = base | credit
            sc = tr.init(pisa_m, opt, comp, seed=23, steps=4, device="cpu")
            sm = tr.init(pisa_m, opt, comp, seed=23, steps=4, device="metal")
            lc0, lm0 = tr.loss(sc, toks, lbls), tr.loss(sm, toks, lbls)
            assert abs(lc0 - lm0) < 1e-4
            sc1, mc1 = tr.step(sc, toks, lbls)
            sm1, mm1 = tr.step(sm, toks, lbls)
            assert math.isfinite(mc1.loss) and abs(mc1.loss - mm1.loss) < 1e-4
            assert abs(tr.loss(sc1, toks, lbls) - tr.loss(sm1, toks, lbls)) < 2e-3


@pytest.mark.skipif(not _HAS_RUST, reason="bx extension unavailable")
def test_dosair() -> None:
    """Certified IR DoSA matches brute-force exact Top-K on CPU and Metal 4."""
    import numpy as np

    def brute_topk(
        q: np.ndarray,
        k: np.ndarray,
        w: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        top_k: int,
    ) -> list[list[float]]:
        qf = q.astype(np.float32)
        kf = k.astype(np.float32)
        wf = w.astype(np.float32)
        out: list[list[float]] = []
        for r in range(qf.shape[0]):
            s, e = int(starts[r]), int(ends[r])
            if s >= e or top_k == 0:
                out.append([])
                continue
            dots = np.maximum(qf[r] @ kf[s:e].T, 0.0)
            sc = (wf[r : r + 1] @ dots).reshape(-1)
            kk = min(top_k, e - s)
            order = np.argsort(-sc, kind="stable")[:kk]
            out.append([float(sc[i]) for i in order])
        return out

    rng = np.random.default_rng(1234)
    rows, heads, dim, keys, top_k = 4, 16, 32, 128, 8
    q = rng.standard_normal((rows, heads, dim)).astype(np.float32)
    k = rng.standard_normal((keys, dim)).astype(np.float32)
    w = rng.uniform(-0.2, 0.3, size=(rows, heads)).astype(np.float32)
    starts = np.zeros(rows, dtype=np.int64)
    ends = np.array([keys - 3, keys - 2, keys - 1, keys], dtype=np.int64)
    want = brute_topk(q, k, w, starts, ends, top_k)

    devs = ("cpu", "metal") if sys.platform == "darwin" else ("cpu",)
    for dev in devs:
        idx, scr, st = tr.dosa_topk(q, k, w, starts, ends, top_k, budget=6, device=dev)
        assert st.scored_full > 0 and st.fallback_rows == 0
        for r in range(rows):
            assert len(idx[r]) == len(set(idx[r])) == top_k
            assert all(starts[r] <= j < ends[r] for j in idx[r])
            assert np.allclose(scr[r], want[r], rtol=1e-4, atol=1e-4)

        # Adversarial hot case (single active positive head + negative background).
        qh = np.zeros((2, 16, 32), dtype=np.float32)
        qh[:, 0, :] = rng.choice([-1.0, 1.0], size=32).astype(np.float32)
        kh = rng.choice([-1.0, 1.0], size=(128, 32)).astype(np.float32)
        kh[120:] *= 4.0
        wh = np.full((2, 16), -0.125, dtype=np.float32)
        wh[:, 0] = 0.25
        sh = np.zeros(2, dtype=np.int64)
        eh = np.array([128, 128], dtype=np.int64)
        want_h = brute_topk(qh, kh, wh, sh, eh, 4)
        ih, scrh, sth = tr.dosa_topk(qh, kh, wh, sh, eh, 4, budget=4, device=dev)
        for r in range(2):
            assert len(ih[r]) == 4
            assert np.allclose(scrh[r], want_h[r], rtol=1e-4, atol=1e-4)
        assert sth.skip_rate > 0.5 and sth.pruned > 0

        # Tight capacity triggers exhaustive exact fallback without losing exactness.
        ifb, scfb, stfb = tr.dosa_topk(
            q, k, w, starts, ends, top_k, budget=4, capacity=2, device=dev
        )
        assert stfb.fallback_rows > 0
        for r in range(rows):
            assert len(ifb[r]) == top_k
            assert np.allclose(scfb[r], want[r], rtol=1e-4, atol=1e-4)

        # Empty / degenerate windows.
        ie, se, _ = tr.dosa_topk(
            q[:2],
            k,
            w[:2],
            np.array([5, 0], dtype=np.int64),
            np.array([5, 2], dtype=np.int64),
            4,
            device=dev,
        )
        assert ie[0] == [] and se[0] == [] and len(ie[1]) == 2
