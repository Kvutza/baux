"""baux candidate generation for Ax experiments."""

from __future__ import annotations

from typing import override

import numpy as np

try:
    from ax.core.parameter import ParameterType, RangeParameter
    from ax.generation_strategy.external_generation_node import ExternalGenerationNode
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        'Ax adapter requires optional extra; install with `pip install "baux[ax]"`',
        name=exc.name,
    ) from exc

from ._trials import Loop, Space
from .config.optimizer import OptimizerConfig


def _space(experiment):
    search = experiment.search_space
    if search.parameter_constraints:
        raise ValueError("parameter constraints are not supported by the baux adapter")
    bounds, logs = {}, []
    for name, parameter in search.parameters.items():
        if (
            not isinstance(parameter, RangeParameter)
            or parameter.parameter_type != ParameterType.FLOAT
        ):
            raise ValueError("baux requires continuous floating-point range parameters")
        if (
            parameter.is_fidelity
            or parameter.logit_scale
            or parameter.digits is not None
        ):
            raise ValueError(
                "fidelity, logit, and rounded parameters are not supported"
            )
        bounds[name] = (parameter.lower, parameter.upper)
        if parameter.log_scale:
            logs.append(name)
    return Space(bounds, logs)


def _objective(experiment):
    config = experiment.optimization_config
    if config is None or not config.objective.is_single_objective:
        raise ValueError("baux's Ax adapter requires one unscalarized objective")
    if config.outcome_constraints:
        raise ValueError("outcome constraints are not supported by the baux adapter")
    if config.pruning_target_parameterization is not None:
        raise ValueError("parameter pruning is not supported by the baux adapter")
    metric, weight = config.objective.metric_weights[0]
    if not np.isfinite(weight) or weight == 0:
        raise ValueError("the objective coefficient must be finite and nonzero")
    return metric, weight


class GenerationNode(ExternalGenerationNode):
    """Keep Ax orchestration and use baux to generate continuous candidates.

    Known SEMs are squared before passing observation variance to baux. Failed,
    abandoned, and running trials are not treated as completed observations.
    Reattaching a fresh node warm-starts from data, not from an optimizer checkpoint.
    Use one generating process; pending points are excluded without fantasizing.
    """

    def __init__(
        self,
        *,
        config: OptimizerConfig | None = None,
        seed: int | None = None,
        name: str = "baux",
    ) -> None:
        super().__init__(name=name)
        self._config = config
        self._seed = seed
        self._loop = None
        self._bound = None

    @override
    def update_generator_state(self, experiment, data):
        domain = _space(experiment)
        metric, weight = _objective(experiment)
        signature = (
            id(experiment),
            domain.names,
            domain.limits.tolist(),
            domain.logs.tolist(),
            metric,
            weight,
        )
        if self._bound is not None and self._bound != signature:
            raise ValueError(
                "use a new baux node when the experiment or its contract changes"
            )
        if self._loop is None:
            self._loop = Loop(domain, self._config, self._seed)
            self._bound = signature
        self._loop.update(self._records(experiment, data, metric, weight))

    def _records(self, experiment, data, metric, weight):
        frame = data.df
        records = {}
        for index, trial in sorted(experiment.trials.items()):
            if not trial.status.is_completed:
                continue
            for arm in trial.arms:
                rows = frame[
                    (frame.trial_index == index)
                    & (frame.arm_name == arm.name)
                    & (frame.metric_signature == metric)
                ]
                if len(rows) != 1:
                    raise ValueError(
                        "each completed arm needs exactly one objective observation"
                    )
                row = rows.iloc[0]
                sem = float(row["sem"])
                if not np.isnan(sem) and (not np.isfinite(sem) or sem < 0):
                    raise ValueError(
                        "SEM must be nonnegative and finite, or NaN if unknown"
                    )
                variance = None if np.isnan(sem) else (sem * weight) ** 2
                score = float(row["mean"]) * weight
                records[f"{index}:{arm.name}"] = (arm.parameters, score, variance)
        return records

    @override
    def get_next_candidate(self, pending_parameters):
        if self._loop is None:
            raise RuntimeError(
                "update the baux node with the experiment before generating"
            )
        return self._loop.suggest(pending_parameters)


# Existing callers retain the identical class, including Ax state semantics.
Node = GenerationNode

__all__ = ["GenerationNode"]
