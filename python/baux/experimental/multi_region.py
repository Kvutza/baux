"""Experimental multi-trust-region batch allocation, scoring, and selection."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast

import numpy as np

from .region_types import (
    CandidateProposal,
    RegionBatch,
    RegionCandidate,
    SharingPolicy,
)

if TYPE_CHECKING:
    from ..baux_rust import MultiTrustRegion

type _BatchTuple = tuple[int, int, int]
type _CandTuple = tuple[int, int, int, float]
type _CandInput = RegionCandidate | _CandTuple
type _PropInput = CandidateProposal | tuple[int, int, object]
type _PropResult = Sequence[_PropInput] | CandidateProposal | None


class _RegionState(Protocol):
    def allocate(self, budget: int) -> Sequence[_BatchTuple]: ...
    def select(
        self, candidates: list[_CandTuple], num_arms: int
    ) -> list[_CandTuple] | tuple[list[_CandTuple], _RegionState]: ...
    def tell(self, *args: object) -> object: ...
    def restart_region(self, region: int, new_center: np.ndarray) -> object: ...
    def variance(self, region: int) -> float | None: ...


class RegionRound(NamedTuple):
    """Batches, proposals, scored candidates, and selected arms for one round."""

    batches: list[RegionBatch]
    proposals: list[CandidateProposal]
    candidates: list[RegionCandidate]
    selected: list[RegionCandidate]


def _policy(sharing_policy: SharingPolicy | str) -> str:
    if isinstance(sharing_policy, SharingPolicy):
        return sharing_policy.value
    return str(sharing_policy)


def make_region(
    num_dim: int,
    num_regions: int = 4,
    sharing_policy: SharingPolicy | str = SharingPolicy.BOX_CONTAIN,
    seed: int | None = None,
) -> MultiTrustRegion:
    """Construct a native `MultiTrustRegion` state with the given sharing policy."""
    from . import MultiTrustRegion

    return MultiTrustRegion(
        num_dim=num_dim,
        num_regions=num_regions,
        sharing_policy=_policy(sharing_policy),
        seed=seed,
    )


def allocate_batches(
    state: _RegionState,
    budget: int,
    utility: Sequence[float] | np.ndarray | None = None,
) -> list[RegionBatch]:
    """Allocate candidate generation slices across active trust regions."""
    if utility is None:
        raw_batches = state.allocate(budget)
    else:
        alloc_with = getattr(state, "allocate_with", None)
        if not callable(alloc_with):
            raise TypeError(
                f"{type(state).__name__} does not support utility-weighted allocation"
            )
        raw_batches = alloc_with(budget, np.asarray(utility, dtype=float))
    return [RegionBatch(*batch) for batch in raw_batches]


def _coercecand(candidate: _CandInput) -> RegionCandidate:
    return (
        candidate
        if isinstance(candidate, RegionCandidate)
        else RegionCandidate(*candidate)
    )


def select_candidates(
    state: _RegionState,
    candidates: Sequence[_CandInput],
    num_arms: int,
) -> list[RegionCandidate]:
    """Select the top `num_arms` candidates across regions using `state`."""
    raw_candidates = [_coercecand(candidate) for candidate in candidates]
    res = state.select(
        [
            (candidate.index, candidate.region, candidate.seed, candidate.score)
            for candidate in raw_candidates
        ],
        num_arms,
    )
    selected = res[0] if isinstance(res, tuple) else res
    return [RegionCandidate(*candidate) for candidate in selected]


def _coerceproposal(candidate: _PropInput) -> CandidateProposal:
    if isinstance(candidate, CandidateProposal):
        return candidate
    region, seed, payload = candidate
    return CandidateProposal(int(region), int(seed), payload)


class RegionalSearchLoop:
    """End-to-end experimental loop around a multi-trust-region state."""

    def __init__(self, state: _RegionState) -> None:
        self._inner: _RegionState = state

    @property
    def state(self) -> _RegionState:
        """Return the underlying immutable Rust MultiTrustRegion state."""
        return self._inner

    @state.setter
    def state(self, value: _RegionState) -> None:
        self._inner = value

    def allocate(
        self, budget: int, utility: Sequence[float] | np.ndarray | None = None
    ) -> list[RegionBatch]:
        """Allocate candidate generation batches across regions for `budget`."""
        return allocate_batches(self._inner, budget, utility)

    def propose(
        self,
        budget: int,
        proposal_fn: Callable[[RegionBatch], _PropResult],
        utility: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[list[RegionBatch], list[CandidateProposal]]:
        """Allocate region batches and collect proposals from `proposal_fn`."""
        batches = self.allocate(budget, utility)
        proposals: list[CandidateProposal] = []
        for batch in batches:
            produced = proposal_fn(batch)
            if produced is None:
                continue
            if isinstance(produced, CandidateProposal):
                proposals.append(produced)
                continue
            proposals.extend(map(_coerceproposal, produced))
        return batches, proposals

    def score(
        self,
        proposals: Sequence[_PropInput],
        scorer: Callable[[CandidateProposal], float],
    ) -> list[RegionCandidate]:
        """Score each proposal and return indexed `RegionCandidate` records."""
        scored: list[RegionCandidate] = []
        for index, proposal in enumerate(map(_coerceproposal, proposals)):
            scored.append(
                RegionCandidate(
                    index=index,
                    region=proposal.region,
                    seed=proposal.seed,
                    score=float(scorer(proposal)),
                )
            )
        return scored

    def select(
        self, candidates: Sequence[_CandInput], num_arms: int
    ) -> list[RegionCandidate]:
        """Select `num_arms` candidates from `candidates` using the underlying state."""
        raw_candidates = [_coercecand(candidate) for candidate in candidates]
        res = self._inner.select(
            [
                (candidate.index, candidate.region, candidate.seed, candidate.score)
                for candidate in raw_candidates
            ],
            num_arms,
        )
        if isinstance(res, tuple):
            selected, next_state = res
            self._inner = next_state
        else:
            selected = res
        return [RegionCandidate(*candidate) for candidate in selected]

    def run_round(
        self,
        *,
        budget: int,
        proposal_fn: Callable[[RegionBatch], _PropResult],
        scorer: Callable[[CandidateProposal], float],
        num_arms: int | None = None,
        utility: Sequence[float] | np.ndarray | None = None,
    ) -> RegionRound:
        """Execute one full propose-score-select round and return a `RegionRound`."""
        batches, proposals = self.propose(budget, proposal_fn, utility)
        candidates = self.score(proposals, scorer)
        k_sel = len(candidates) if num_arms is None else int(num_arms)
        selected = self.select(candidates, k_sel)
        return RegionRound(
            batches=batches,
            proposals=proposals,
            candidates=candidates,
            selected=selected,
        )

    def tell(
        self, x: np.ndarray, y: np.ndarray, y_var: np.ndarray | None = None
    ) -> _RegionState:
        """Record observations `(x, y, y_var)` into the multi-trust-region state."""
        x = np.array(x, dtype=float, copy=True)
        y = np.array(y, dtype=float, copy=True)
        x.flags.writeable = False
        y.flags.writeable = False
        if y_var is not None:
            y_var = np.array(y_var, dtype=float, copy=True)
            y_var.flags.writeable = False
        res = self._inner.tell(x, y) if y_var is None else self._inner.tell(x, y, y_var)
        if res is not None:
            self._inner = cast("_RegionState", res)
        return self._inner

    def restart_region(self, region: int, new_center: np.ndarray) -> _RegionState:
        """Restart `region` centered at `new_center`."""
        res = self._inner.restart_region(region, new_center)
        if res is not None:
            self._inner = cast("_RegionState", res)
        return self._inner

    def variance(self, region: int) -> float | None:
        """Return the current posterior variance estimate for `region`."""
        return self._inner.variance(region)

    def fork(self) -> RegionalSearchLoop:
        """Fork the search loop with an independent copy of the underlying state."""
        fork_fn = getattr(self._inner, "fork", None)
        inner = cast("_RegionState", fork_fn()) if callable(fork_fn) else self._inner
        return RegionalSearchLoop(inner)


multi_region = sys.modules[__name__]


__all__ = [
    "CandidateProposal",
    "RegionBatch",
    "RegionCandidate",
    "RegionRound",
    "RegionalSearchLoop",
    "SharingPolicy",
    "allocate_batches",
    "make_region",
    "multi_region",
    "select_candidates",
]
