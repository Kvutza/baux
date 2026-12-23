"""Transparent Optax-style pretraining presets and separated `CompileConfig`."""

from __future__ import annotations

from dataclasses import dataclass

from .credit import Backprop, CreditTx
from .groups import (
    MatInput,
    adam,
    gated_norm,
    partition,
    row_norm,
    vec_norm,
)
from .optim import (
    DTYPE_NAMES,
    DTypeName,
    RecipeName,
    Schedule,
    _checkrecipe,
    warmup_decay,
)
from .policy import ada_scale, scale_lr, weight_decay
from .stages import (
    block_polar,
    col_scale,
    diag_equil,
    momentum,
    nystrom_left,
    polar,
    rms_equil,
    secant,
    spiked_polar,
)
from .tx import OptSpec, chain


@dataclass(frozen=True)
class CompileConfig:
    """Execution/compilation settings orthogonal to optimizer math."""

    dtype: DTypeName = "bf16"
    recipe: RecipeName = "fuse"
    history: str | None = None
    manifest: str | None = None

    def __post_init__(self) -> None:
        if self.dtype not in DTYPE_NAMES:
            raise ValueError(
                f"unsupported dtype {self.dtype!r}; expected 'f32', 'bf16', or 'f16'"
            )
        _checkrecipe(self.recipe)


_BACKPROP = Backprop()


def _sched(schedule: Schedule | None) -> Schedule:
    return warmup_decay() if schedule is None else schedule


def muon_moe(
    lr: float = 0.0025,
    lr_embed: float = 0.004,
    *,
    beta: float = 0.95,
    decay: float = 0.01,
    steps: int = 5,
    credit: CreditTx = _BACKPROP,
    schedule: Schedule | None = None,
) -> OptSpec:
    """Explicit `MoE` Muon preset (`polar` trunk/experts, unified `adam` heads)."""
    mat = chain(momentum(beta), polar(steps), weight_decay(decay), scale_lr(lr))
    head = chain(adam(), weight_decay(decay), scale_lr(lr_embed))
    nhead = chain(adam(), scale_lr(lr_embed))
    return chain(
        credit,
        partition(trunk=mat, experts=mat, embed=head, norms=nhead),
        _sched(schedule),
    )


def block_moe(
    lr: float = 0.0025,
    lr_embed: float = 0.008,
    *,
    beta: float = 0.9,
    decay: float = 0.01,
    rank: int = 0,
    width: int = 0,
    credit: CreditTx = _BACKPROP,
    schedule: Schedule | None = None,
) -> OptSpec:
    """[BAUX-experimental] `MoE` block-polar preset (`diag_equil + block_polar`)."""
    mat = chain(
        momentum(beta),
        diag_equil(),
        block_polar(rank=rank, width=width),
        weight_decay(decay),
        scale_lr(lr),
    )
    return chain(
        credit,
        partition(
            trunk=mat,
            experts=mat,
            embed=chain(row_norm(), weight_decay(decay), scale_lr(lr_embed)),
            norms=chain(vec_norm(), scale_lr(lr_embed)),
        ),
        _sched(schedule),
    )


def equil_moe(
    lr: float = 0.0025,
    lr_embed: float = 0.008,
    *,
    beta: float = 0.9,
    decay: float = 0.01,
    steps: int = 5,
    credit: CreditTx = _BACKPROP,
    schedule: Schedule | None = None,
) -> OptSpec:
    """Explicit `MoE` equilibrated Polar preset (`rms_equil + polar`, `adam`)."""
    mat = chain(
        momentum(beta), rms_equil(0.9), polar(steps), weight_decay(decay), scale_lr(lr)
    )
    return chain(
        credit,
        partition(
            trunk=mat,
            experts=mat,
            embed=chain(adam(), weight_decay(decay), scale_lr(lr_embed)),
            norms=chain(adam(), scale_lr(lr_embed)),
        ),
        _sched(schedule),
    )


def nystrom_moe(
    lr: float = 0.0025,
    lr_embed: float = 0.008,
    *,
    beta: float = 0.9,
    decay: float = 0.01,
    rank: int = 8,
    experts: MatInput | None = None,
    credit: CreditTx = _BACKPROP,
    schedule: Schedule | None = None,
) -> OptSpec:
    """Explicit `MoE` Newton-Polar preset (`nystrom_left + polar`, `col_scale`)."""
    tr = chain(
        momentum(beta),
        nystrom_left(rank=rank),
        polar(5),
        weight_decay(decay),
        scale_lr(lr),
    )
    ex = (
        chain(momentum(beta), col_scale(), weight_decay(decay), scale_lr(lr))
        if experts is None
        else experts
    )
    return chain(
        credit,
        partition(
            trunk=tr,
            experts=ex,
            embed=chain(adam(), weight_decay(decay), scale_lr(lr_embed)),
            norms=chain(adam(), scale_lr(lr_embed)),
        ),
        _sched(schedule),
    )


def spiked_moe(
    lr: float = 0.0025,
    lr_embed: float = 0.008,
    *,
    beta: float = 0.9,
    alpha: float = 0.25,
    decay: float = 0.01,
    rank: int = 8,
    credit: CreditTx = _BACKPROP,
    schedule: Schedule | None = None,
) -> OptSpec:
    """[BAUX-experimental] `MoE` spiked (`secant + rms_equil + spiked_polar`)."""
    mat = chain(
        secant(beta, alpha),
        rms_equil(0.9),
        spiked_polar(rank=rank, bulk="cut"),
        ada_scale(0.9),
        weight_decay(decay),
        scale_lr(lr),
    )
    return chain(
        credit,
        partition(
            trunk=mat,
            experts=mat,
            embed=chain(adam(), weight_decay(decay), scale_lr(lr_embed)),
            norms=chain(adam(), scale_lr(lr_embed)),
        ),
        _sched(schedule),
    )


def muon_dense(
    lr: float = 0.0025,
    lr_embed: float = 0.004,
    *,
    beta: float = 0.95,
    decay: float = 0.01,
    steps: int = 5,
    credit: CreditTx = _BACKPROP,
    schedule: Schedule | None = None,
) -> OptSpec:
    """Explicit dense Transformer Muon preset (`polar`, `col_scale`, `gated_norm`)."""
    return chain(
        credit,
        partition(
            trunk=chain(
                momentum(beta), polar(steps), weight_decay(decay), scale_lr(lr)
            ),
            embed=chain(
                col_scale(0.01, beta=0.9), weight_decay(decay), scale_lr(lr_embed)
            ),
            norms=chain(gated_norm(), scale_lr(lr_embed)),
        ),
        _sched(schedule),
    )


def block_dense(
    lr: float = 0.0025,
    lr_embed: float = 0.008,
    *,
    beta: float = 0.9,
    decay: float = 0.01,
    rank: int = 0,
    width: int = 0,
    credit: CreditTx = _BACKPROP,
    schedule: Schedule | None = None,
) -> OptSpec:
    """Explicit dense Transformer Polylog-Block preset (`diag_equil + block_polar`)."""
    return chain(
        credit,
        partition(
            trunk=chain(
                momentum(beta),
                diag_equil(),
                block_polar(rank=rank, width=width),
                weight_decay(decay),
                scale_lr(lr),
            ),
            embed=chain(row_norm(), weight_decay(decay), scale_lr(lr_embed)),
            norms=chain(vec_norm(), scale_lr(lr_embed)),
        ),
        _sched(schedule),
    )


def equil_dense(
    lr: float = 0.0025,
    lr_embed: float = 0.008,
    *,
    beta: float = 0.9,
    decay: float = 0.01,
    steps: int = 5,
    credit: CreditTx = _BACKPROP,
    schedule: Schedule | None = None,
) -> OptSpec:
    """Explicit dense Transformer bi-diagonal Polar preset."""
    return chain(
        credit,
        partition(
            trunk=chain(
                momentum(beta),
                rms_equil(0.9),
                polar(steps),
                weight_decay(decay),
                scale_lr(lr),
            ),
            embed=chain(
                col_scale(0.01, beta=0.9), weight_decay(decay), scale_lr(lr_embed)
            ),
            norms=chain(gated_norm(), scale_lr(lr_embed)),
        ),
        _sched(schedule),
    )


def nystrom_dense(
    lr: float = 0.0025,
    lr_embed: float = 0.008,
    *,
    beta: float = 0.9,
    decay: float = 0.01,
    rank: int = 8,
    credit: CreditTx = _BACKPROP,
    schedule: Schedule | None = None,
) -> OptSpec:
    """Explicit dense Transformer Newton-Polar preset."""
    return chain(
        credit,
        partition(
            trunk=chain(
                momentum(beta),
                nystrom_left(rank=rank),
                polar(5),
                weight_decay(decay),
                scale_lr(lr),
            ),
            embed=chain(
                col_scale(0.01, beta=0.9), weight_decay(decay), scale_lr(lr_embed)
            ),
            norms=chain(gated_norm(), scale_lr(lr_embed)),
        ),
        _sched(schedule),
    )


__all__ = [
    "CompileConfig",
    "block_dense",
    "block_moe",
    "equil_dense",
    "equil_moe",
    "muon_dense",
    "muon_moe",
    "nystrom_dense",
    "nystrom_moe",
    "spiked_moe",
]
