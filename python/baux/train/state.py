"""Linearly-owned immutable training `State`, `Pending`, and telemetry types."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .profile import PlanInfo

if TYPE_CHECKING:
    from ..baux_rust import _Arena, _Pending
    from .model import Model, _LayoutEntry
    from .optim import Optimizer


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
class State:
    """Linearly-owned immutable token over a resident unified-IR parameter arena.

    Pure transitions (`step`, `scan`, `submit`, `load`) donate the underlying
    arena from `state` to `next_state` with zero weight copies. Reusing a
    consumed `State` raises `ValueError`.
    """

    model: Model
    optimizer: Optimizer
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
