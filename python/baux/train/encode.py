"""Wire encoder from composable 4-stage `OptSpec` to Rust `bx.train` dicts."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from .credit import Backprop, CreditTx, Eki, Kacz, backprop, eki, kacz
from .groups import (
    EmbedTx,
    GroupPartition,
    NormTx,
    embed_adam,
    embed_polya,
    embed_rowpoly,
    embed_tiedlmo,
    norm_adam,
    norm_gated,
    norm_pvec,
    partition,
)
from .matrix import (
    MatrixTx,
    scale_krondiag,
    scale_kronpolar,
    scale_mnddiag,
    scale_mndpolar,
    scale_newton,
    scale_polar,
    scale_polya,
    scale_polypolar,
    scale_relfaml,
    scale_rmt,
    scale_strip,
)
from .optim import Optimizer, OptModeName
from .policy import GuardTx, ProxTx
from .presets import CompileConfig
from .stages import MetricTx, MomTx, SpectralTx
from .tx import OptSpec

ArchName = Literal["dense", "moe"]


def _enccredit(credit: CreditTx) -> dict[str, object]:
    if isinstance(credit, Backprop):
        return {"kind": "backprop"}
    if isinstance(credit, Kacz):
        return {
            "kind": "kacz",
            "rows": int(credit.rows),
            "iters": int(credit.iters),
            "vel": float(credit.vel),
            "spd_steps": int(credit.spd_steps),
            "ridge": float(credit.ridge),
            "deflate": bool(credit.deflate),
        }
    return {
        "kind": "eki",
        "rows": int(credit.rows),
        "iters": int(credit.iters),
        "ridge": float(credit.ridge),
    }


def _encmom(mom: MomTx) -> dict[str, object]:
    if mom.kind == "secant":
        return {"kind": "secant", "beta": float(mom.beta), "alpha": float(mom.alpha)}
    if mom.kind == "mona":
        return {"kind": "mona", "beta": float(mom.beta), "smooth": float(mom.smooth)}
    return {"kind": "momentum", "beta": float(mom.beta)}


def _encmetric(metric: MetricTx) -> dict[str, object]:
    if metric.kind == "rms_equil":
        return {"kind": "rms_equil", "beta": float(metric.beta)}
    if metric.kind in ("nystrom_left", "nystrom_both"):
        return {
            "kind": metric.kind,
            "rank": int(metric.rank),
            "beta": float(metric.beta),
            "ridge": float(metric.ridge),
        }
    return {"kind": metric.kind}


def _encspec(sp: SpectralTx) -> dict[str, object]:
    if sp.kind == "col_scale":
        return {"kind": "col_scale", "ridge": float(sp.ridge), "beta": float(sp.beta)}
    if sp.kind == "polar":
        return {"kind": "polar", "steps": int(sp.steps)}
    if sp.kind == "spiked_polar":
        return {"kind": "spiked_polar", "rank": int(sp.rank), "bulk": sp.bulk}
    if sp.kind == "hadamard_polar":
        return {"kind": "hadamard_polar", "width": int(sp.width)}
    if sp.kind == "block_polar":
        return {
            "kind": "block_polar",
            "rank": int(sp.rank),
            "width": int(sp.width),
        }
    return {"kind": "spec_norm"}


def _encmatrix(tx: MatrixTx, opt: OptSpec) -> dict[str, object]:
    mom = tx.mom if tx.mom_set else replace(tx.mom, beta=float(opt.momentum))
    return {
        "mom": _encmom(mom),
        "metric": _encmetric(tx.metric),
        "spectral": _encspec(tx.spectral),
        "ada_beta": None if tx.ada_beta is None else float(tx.ada_beta),
        "tangent_proj": bool(tx.tangent_proj or opt.metric_gs),
        "decay": float(opt.decay if tx.decay is None else tx.decay),
        "lr": float(opt.lr if tx.lr is None else tx.lr),
    }


def _encembed(tx: EmbedTx, opt: OptSpec) -> dict[str, object]:
    lr = float(opt.lr_embed if tx.lr is None else tx.lr)
    decay = float(opt.decay if tx.decay is None else tx.decay)
    if tx.kind == "tied_lmo":
        return {
            "kind": "tied_lmo",
            "cap": float(tx.cap),
            "lr": lr,
            "decay": decay,
            "beta": float(tx.beta),
        }
    if tx.kind == "col_scale":
        return {
            "kind": "col_scale",
            "beta": float(tx.beta),
            "ridge": float(tx.ridge),
            "lr": lr,
            "decay": decay,
        }
    if tx.kind == "row_norm":
        beta = float(tx.beta if tx.beta_set else opt.momentum)
        return {"kind": "row_norm", "lr": lr, "decay": decay, "beta": beta}
    beta = float(tx.beta if tx.beta_set else 0.8)
    return {"kind": "adam", "lr": lr, "decay": decay, "beta": beta}


def _encnorm(tx: NormTx, opt: OptSpec, emb_lr: float) -> dict[str, object]:
    lr = float(emb_lr if tx.lr is None else tx.lr)
    decay = float(0.0 if tx.decay is None else tx.decay)
    kind = {"adam": "adam", "gated": "gated_norm", "vec_norm": "vec_norm"}[tx.kind]
    def_b = float(opt.momentum) if tx.kind == "vec_norm" else 0.8
    beta = float(def_b if tx.beta is None else tx.beta)
    return {"kind": kind, "lr": lr, "decay": decay, "beta": beta}


def _encguard(guard: GuardTx) -> dict[str, object]:
    return {
        "beta": float(guard.beta),
        "spike": float(guard.spike),
        "floor": float(guard.floor),
    }


def _encprox(prox: ProxTx) -> dict[str, object]:
    return {
        "kind": prox.kind,
        "gamma": float(prox.gamma),
        "gp": float(prox.gp),
        "tau": float(prox.tau),
    }


def _checkdense(opt: OptSpec) -> None:
    g = opt.groups
    if isinstance(opt.credit, Eki):
        raise ValueError("eki credit transform is unsupported on dense arch")
    if g.experts is not None:
        raise ValueError(
            "dense Transformer has no routed MoE experts; omit experts transform"
        )
    if g.embed.kind == "adam":
        raise ValueError("embed 'adam' is unsupported on dense arch")
    if g.norms.kind == "adam":
        raise ValueError("norm 'adam' is unsupported on dense arch")


def _checkmoe(opt: OptSpec) -> None:
    g = opt.groups
    if g.trunk.metric.kind == "nystrom_both" and g.trunk.spectral.kind == "spec_norm":
        raise ValueError("nystrom_both + spec_norm (kron-diag) is unsupported for MoE")
    if g.experts is None:
        raise ValueError(
            "MoE requires an explicit experts transform (no silent auto fallback)"
        )
    if g.embed.kind == "col_scale":
        raise ValueError("embed 'col_scale' is unsupported for MoE")
    if g.norms.kind == "gated":
        raise ValueError("norm 'gated_norm' is unsupported for MoE")


def encode_opt(opt: OptSpec, *, arch: ArchName) -> dict[str, object]:
    """Validate and serialize 4-stage `OptSpec` into the Rust PyO3 wire dict."""
    if arch == "dense":
        _checkdense(opt)
    else:
        _checkmoe(opt)
    g = opt.groups
    emb_lr = float(opt.lr_embed if g.embed.lr is None else g.embed.lr)
    groups: dict[str, object] = {
        "trunk": _encmatrix(g.trunk, opt),
        "embed": _encembed(g.embed, opt),
        "norms": _encnorm(g.norms, opt, emb_lr),
    }
    if g.experts is not None:
        groups["experts"] = _encmatrix(g.experts, opt)
    out: dict[str, object] = {
        "credit": _enccredit(opt.credit),
        "groups": groups,
        "lr": float(opt.lr),
        "lr_embed": emb_lr,
        "momentum": float(opt.momentum),
        "decay": float(opt.decay),
        "metric_gs": bool(opt.metric_gs),
    }
    if opt.guard is not None:
        out["guard"] = _encguard(opt.guard)
    if opt.prox is not None:
        out["prox"] = _encprox(opt.prox)
    return out


def _legmatrix(mode: OptModeName, opt: Optimizer) -> MatrixTx:
    r, w, st = int(opt.kron_rank), int(opt.strip_width), int(opt.polar_steps)
    ridge, ada = float(opt.ridge), bool(opt.ada_ns)
    builders = {
        "polar": lambda: scale_polar(steps=st, ada_ns=ada),
        "equil_polar": lambda: scale_mndpolar(steps=st, ada_ns=ada),
        "equil_diag": scale_mnddiag,
        "col_scale": lambda: scale_polya(ridge=ridge),
        "nystrom_polar": lambda: scale_kronpolar(
            rank=max(r, 1), steps=st, ada_ns=ada, ridge=ridge
        ),
        "nystrom_diag": lambda: scale_krondiag(rank=max(r, 1), ridge=ridge),
        "nystrom_left": lambda: scale_newton(
            rank=max(r, 1), steps=st, ada_ns=ada, ridge=ridge
        ),
        "spiked_polar": lambda: scale_rmt(rank=r),
        "secant_spiked": lambda: scale_relfaml(rank=r, secant_alpha=float(opt.secant)),
        "hadamard_polar": lambda: scale_strip(width=max(w, 4)),
        "block_polar": lambda: scale_polypolar(rank=r, width=w),
    }
    mat = builders[mode]()
    tan = bool(opt.metric_gs) and mode != "col_scale"
    return replace(
        mat,
        mom=replace(mat.mom, beta=float(opt.momentum)),
        tangent_proj=tan,
        decay=float(opt.decay),
        lr=float(opt.lr),
        mom_set=True,
    )


def _legexpert(opt: Optimizer, trunk: MatrixTx) -> MatrixTx:
    ex = opt.expert_opt
    if ex == "col_scale":
        return _legmatrix("col_scale", opt)
    if ex == "polar":
        return _legmatrix("polar", opt)
    if ex == "match":
        if not trunk.supports_batched:
            raise ValueError(
                f"{trunk.kind!r} requires per-matrix activations and is unsupported "
                "for batched MoE experts; set expert_opt='col_scale' or 'polar'"
            )
        return trunk
    if trunk.supports_batched:
        return trunk
    if trunk.kind == "nystrom_diag":
        raise ValueError("kron-diag is unsupported for MoE")
    return _legmatrix("col_scale", opt)


def _legembed(opt: Optimizer, arch: ArchName) -> EmbedTx:
    em = opt.embed_opt
    cap = float(opt.tied_cap)
    if em == "auto":
        if cap > 0.0:
            base = embed_tiedlmo(cap)
        elif opt.mode == "block_polar":
            base = embed_rowpoly()
        else:
            base = embed_adam() if arch == "moe" else embed_polya()
    elif em == "tied_lmo":
        base = embed_tiedlmo(cap)
    elif cap > 0.0:
        raise ValueError(
            f"embed_opt={em!r} conflicts with tied_cap > 0; "
            "set tied_cap=0 or embed_opt='tied_lmo'"
        )
    elif em == "row_norm":
        base = embed_rowpoly()
    else:
        base = embed_adam() if em == "adam" else embed_polya()
    return replace(base, lr=float(opt.lr_embed), decay=float(opt.decay))


def _legnorm(opt: Optimizer, arch: ArchName) -> NormTx:
    nm = opt.norm_opt
    if nm == "auto":
        if opt.mode == "block_polar":
            base = norm_pvec()
        else:
            base = norm_adam() if arch == "moe" else norm_gated()
    elif nm == "vec_norm":
        base = norm_pvec()
    else:
        base = norm_adam() if nm == "adam" else norm_gated()
    return replace(base, lr=float(opt.lr_embed), decay=0.0)


def _legcredit(opt: Optimizer, arch: ArchName) -> CreditTx:
    if opt.pull == "kacz":
        iters = int(opt.kacz_iters)
        if arch == "moe" and iters == 0:
            iters = 2
        return kacz(
            rows=int(opt.kacz_rows),
            iters=iters,
            vel=float(opt.kacz_vel),
            spd_steps=12 if arch == "moe" else 24,
            ridge=float(opt.ridge),
        )
    if opt.pull == "eki":
        rows = int(opt.kacz_rows)
        iters = int(opt.kacz_iters) if int(opt.kacz_iters) > 0 else 1
        return eki(rows=rows, iters=iters, ridge=float(opt.ridge))
    return backprop()


def from_legacy(opt: Optimizer, *, arch: ArchName) -> tuple[OptSpec, CompileConfig]:
    """Convert legacy `boep()`/`muon()` `Optimizer` into `(OptSpec, CompileConfig)`."""
    trunk = _legmatrix(opt.mode, opt)
    experts = _legexpert(opt, trunk) if arch == "moe" else None
    groups: GroupPartition = partition(
        trunk=trunk,
        experts=experts,
        embed=_legembed(opt, arch),
        norms=_legnorm(opt, arch),
    )
    spec = OptSpec(
        credit=_legcredit(opt, arch),
        groups=groups,
        lr=float(opt.lr),
        lr_embed=float(opt.lr_embed),
        momentum=float(opt.momentum),
        decay=float(opt.decay),
        metric_gs=bool(opt.metric_gs) and opt.mode != "col_scale",
        schedule=opt.schedule,
    )
    comp = CompileConfig(dtype=opt.dtype, recipe=opt.recipe)
    return spec, comp


__all__ = ["ArchName", "encode_opt", "from_legacy"]
