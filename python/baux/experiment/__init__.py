"""Typed, monoidal Python experiment definitions, structural diffing, and runner."""

from __future__ import annotations

from .._lazy import module_attr

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "MANIFEST_SCHEMA": (".facets", "MANIFEST_SCHEMA"),
    "Arm": (".recipe", "Arm"),
    "ArmDiff": (".reports", "ArmDiff"),
    "ArmSummary": (".results", "ArmSummary"),
    "BoepOpts": (".boep_opts", "BoepOpts"),
    "DiffItem": (".reports", "DiffItem"),
    "ExperimentSpec": (".spec", "ExperimentSpec"),
    "FlowModel": (".workloads", "FlowModel"),
    "FlowWorkload": (".workloads", "FlowWorkload"),
    "FuseTask": (".tasks", "FuseTask"),
    "HardcamlSpec": (".spec", "HardcamlSpec"),
    "ManifoldOpts": (".facets", "ManifoldOpts"),
    "MatvecShape": (".workloads", "MatvecShape"),
    "MatvecWorkload": (".workloads", "MatvecWorkload"),
    "MorboOpts": (".facets", "MorboOpts"),
    "OcamlSpec": (".spec", "OcamlSpec"),
    "OceanTask": (".tasks", "OceanTask"),
    "OptInput": (".recipe", "OptInput"),
    "PairedReport": (".results", "PairedReport"),
    "PlanRow": (".reports", "PlanRow"),
    "PretrainSpec": (".spec", "PretrainSpec"),
    "PythonTask": (".tasks", "PythonTask"),
    "Recipe": (".recipe", "Recipe"),
    "RestartOpts": (".facets", "RestartOpts"),
    "RunResult": (".results", "RunResult"),
    "StudyDiff": (".reports", "StudyDiff"),
    "StudySpec": (".spec", "StudySpec"),
    "SurrogateOpts": (".facets", "SurrogateOpts"),
    "TaskCatalog": (".catalog", "TaskCatalog"),
    "TaskSpec": (".recipe", "TaskSpec"),
    "TokamakTask": (".tasks", "TokamakTask"),
    "ablate": (".catalog", "ablate"),
    "active_arms": (".stats", "active_arms"),
    "adamw": (".recipe", "adamw"),
    "apply_overrides": (".diff", "apply_overrides"),
    "arm": (".catalog", "arm"),
    "boep": (".recipe", "boep"),
    "coerce_recipe": (".recipe", "coerce_recipe"),
    "diff_trees": (".diff", "diff_trees"),
    "dump_json": (".lower", "dump_json"),
    "flip_pval": (".stats", "flip_pval"),
    "format_diff": (".diff", "format_diff"),
    "gaussian": (".recipe", "gaussian"),
    "grid": (".catalog", "grid"),
    "history": (".launch", "history"),
    "holm_adjust": (".stats", "holm_adjust"),
    "lower_hardcaml": (".lower", "lower_hardcaml"),
    "lower_ocaml": (".lower", "lower_ocaml"),
    "lower_opt": (".lower", "lower_opt"),
    "lower_pretrain": (".lower", "lower_pretrain"),
    "lower_study": (".lower", "lower_study"),
    "manifold_opts": (".recipe", "manifold_opts"),
    "morbo_opts": (".recipe", "morbo_opts"),
    "muon": (".recipe", "muon"),
    "muon_vs": (".recipe", "muon_vs"),
    "paired_report": (".stats", "paired_report"),
    "ppo": (".recipe", "ppo"),
    "restart_opts": (".recipe", "restart_opts"),
    "run": (".launch", "run"),
    "single_state": (".recipe", "single_state"),
    "study": (".catalog", "study"),
    "study_diff": (".diff", "study_diff"),
    "surrogate_opts": (".recipe", "surrogate_opts"),
    "task": (".catalog", "task"),
}


def __getattr__(name: str) -> object:
    return module_attr(name, globals())


__all__ = list(_LAZY_ATTRS)
