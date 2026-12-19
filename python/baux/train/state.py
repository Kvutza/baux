"""Linearly-owned immutable training `State`, `Pending`, and telemetry types."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .inspect import StagePolicy, parse_stages
from .profile import PlanInfo

if TYPE_CHECKING:
    from ..bx import _Arena, _Pending
    from .model import Model, _LayoutEntry
    from .optim import Optimizer
    from .tx import OptSpec


@dataclass(frozen=True)
class Metrics:
    """Per-step telemetry emitted by a single neural training transition."""

    loss: float
    lr_scale: float
    guard_scale: float
    backoffs: int
    step_wall_ms: float
    step: int

    @property
    def gpu_ms(self) -> float:
        """Compatibility alias for host-measured step_wall_ms."""
        return self.step_wall_ms


@dataclass(frozen=True)
class WeightStats:
    """Finite-value scan and largest parameter tensor magnitudes."""

    finite: bool
    nan_count: int
    inf_count: int
    max_abs: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class CreditPolicy:
    """Machine-computed credit-assignment summary from the lowered plan."""

    pull: str
    qkv: str
    out: str
    shared: str
    router: str
    routed_moe: str
    readout: str
    attention: str
    swiglu: str
    norms: str
    mhc_site: str
    total_params: int
    matrix_params: int
    zero_wt_params: int
    zero_deriv_params: int
    wt_gemms: int
    deriv_kernels: int
    zero_wt_coverage: float
    zero_deriv_coverage: float


@dataclass(frozen=True)
class State:
    """Linearly-owned immutable token over a resident unified-IR parameter arena.

    Pure transitions (`step`, `scan`, `submit`, `load`) donate the underlying
    arena from `state` to `next_state` with zero weight copies. Reusing a
    consumed `State` raises `ValueError`.
    """

    model: Model
    optimizer: OptSpec | Optimizer
    seq_len: int
    steps: int
    seed: int
    step: int
    lr_scale: float
    device: str
    _arena: _Arena

    @property
    def param_count(self) -> int:
        """Total resident parameter count."""
        return int(self._arena.param_count)

    @property
    def layout(self) -> tuple[_LayoutEntry, ...]:
        """Canonical `(name, offset, shape)` parameter layout."""
        return tuple(
            (name, int(offset), tuple(int(s) for s in shape))
            for name, offset, shape in self._arena.layout()
        )

    @property
    def consumed(self) -> bool:
        """Return whether a prior linear transition has donated this arena."""
        return bool(self._arena.consumed)

    @property
    def plan_info(self) -> PlanInfo:
        """Return active compiled or selected plan telemetry."""
        rec, launches, scratch, trials, dupes, hint = self._arena.plan_info()
        return PlanInfo(
            recipe=str(rec),
            launches=int(launches),
            scratch_bytes=int(scratch),
            trials=int(trials),
            duplicates=int(dupes),
            hint=bool(hint),
        )

    @property
    def group_policy(self) -> tuple[str, str, str, str]:
        """Return resolved `(trunk, expert, embed, norm)` parameter-group policy."""
        trunk, expert, embed, norm = self._arena.group_policy()
        return (str(trunk), str(expert), str(embed), str(norm))

    @property
    def stage_policy(self) -> StagePolicy:
        """Return structured per-group stage breakdown, guard, and prox policy."""
        return parse_stages(self._arena.stage_policy())

    @property
    def credit_policy(self) -> CreditPolicy:
        """Return machine-computed credit-assignment mechanisms and coverage."""
        (
            pull,
            comps,
            total_params,
            matrix_params,
            zero_wt_params,
            zero_deriv_params,
            wt_gemms,
            deriv_kernels,
        ) = self._arena.credit_policy()
        cmap = {str(k): str(v) for k, v in comps}
        tot = int(total_params)
        mat = int(matrix_params)
        zwt = int(zero_wt_params)
        zdr = int(zero_deriv_params)
        return CreditPolicy(
            pull=str(pull),
            qkv=cmap["qkv"],
            out=cmap["out"],
            shared=cmap["shared"],
            router=cmap["router"],
            routed_moe=cmap["routed_moe"],
            readout=cmap["readout"],
            attention=cmap["attention"],
            swiglu=cmap["swiglu"],
            norms=cmap["norms"],
            mhc_site=cmap["mhc_site"],
            total_params=tot,
            matrix_params=mat,
            zero_wt_params=zwt,
            zero_deriv_params=zdr,
            wt_gemms=int(wt_gemms),
            deriv_kernels=int(deriv_kernels),
            zero_wt_coverage=(1.0 if mat == 0 else zwt / mat),
            zero_deriv_coverage=(1.0 if tot == 0 else zdr / tot),
        )

    @property
    def recipe(self) -> str:
        """Return the active compiled or selected plan recipe."""
        return self.plan_info.recipe

    @property
    def launches(self) -> int:
        """Return the number of kernel dispatches in the active plan."""
        return self.plan_info.launches

    @property
    def scratch_bytes(self) -> int:
        """Return the transient scratch footprint in bytes of the active plan."""
        return self.plan_info.scratch_bytes

    def digest(self) -> str:
        """Return the 64-character lowercase hexadecimal BLAKE3 weight digest."""
        return str(self._arena.digest())


class Pending:
    """Handle to an in-flight asynchronous unified-IR training step."""

    def __init__(self, template: State, eff_scale: float, raw: _Pending) -> None:
        self._template = template
        self._eff_scale = eff_scale
        self._raw = raw

    @property
    def done(self) -> bool:
        """Return whether the background training step has completed."""
        return bool(self._raw.done)

    def wait(self) -> tuple[State, Metrics]:
        """Wait (releasing the GIL) and return `(next_state, metrics)`."""
        next_arena, (nll, guard_scale, backoffs, step_wall_ms, step_no) = (
            self._raw.wait()
        )
        next_state = replace(
            self._template,
            step=int(step_no),
            lr_scale=float(self._eff_scale),
            _arena=next_arena,
        )
        metrics = Metrics(
            loss=float(nll),
            lr_scale=float(self._eff_scale),
            guard_scale=float(guard_scale),
            backoffs=int(backoffs),
            step_wall_ms=float(step_wall_ms),
            step=int(step_no),
        )
        return next_state, metrics
