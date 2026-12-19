"""Click CLI entry point for unified-IR corpus training."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import cast

import click

from ..experiment.boep_opts import BoepOpts, _defaults
from .ffi import _ext
from .optim import (
    DTYPE_NAMES,
    EMBED_OPTS,
    EXPERT_OPTS,
    NORM_OPTS,
    OPT_MODES,
    PULL_MODES,
    RECIPE_NAMES,
    SCHED_NAMES,
)

_BOEP = _defaults(BoepOpts)

_CLI_PARAMS: list[click.Parameter] = [
    click.Option(["--preset"], default="fineweb_slowrun_100m_v1"),
    click.Option(
        ["--arch"],
        type=click.Choice(["dense", "mhc4"]),
        default=_BOEP["arch"],
    ),
    click.Option(
        ["--mode"],
        type=click.Choice(OPT_MODES),
        default=_BOEP["mode"],
    ),
    click.Option(
        ["--pull"],
        type=click.Choice(PULL_MODES),
        default=_BOEP["pull"],
    ),
    click.Option(
        ["--expert-opt"],
        type=click.Choice(EXPERT_OPTS),
        default=_BOEP["expert_opt"],
    ),
    click.Option(
        ["--embed-opt"],
        type=click.Choice(EMBED_OPTS),
        default=_BOEP["embed_opt"],
    ),
    click.Option(
        ["--norm-opt"],
        type=click.Choice(NORM_OPTS),
        default=_BOEP["norm_opt"],
    ),
    click.Option(
        ["--dtype"],
        type=click.Choice(DTYPE_NAMES),
        default=_BOEP["dtype"],
    ),
    click.Option(
        ["--device"],
        type=click.Choice(["auto", "metal", "cuda", "cpu"]),
        default="auto",
    ),
    click.Option(
        ["--recipe"],
        type=click.Choice(RECIPE_NAMES),
        default=_BOEP["recipe"],
    ),
    click.Option(["--history-path"], default=None),
    click.Option(["--rounds"], type=int, default=48),
    click.Option(
        ["--seq-len", "--tokens", "seq_len"],
        type=click.IntRange(min=32_768),
        default=32_768,
    ),
    click.Option(
        ["--check-interval", "--val-interval", "check_interval"], type=int, default=48
    ),
    click.Option(["--lr"], type=float, default=_BOEP["lr"]),
    click.Option(["--lr-embed"], type=float, default=_BOEP["lr_embed"]),
    click.Option(["--ridge"], type=float, default=_BOEP["ridge"]),
    click.Option(["--decay"], type=float, default=_BOEP["decay"]),
    click.Option(["--momentum"], type=float, default=_BOEP["momentum"]),
    click.Option(
        ["--schedule"],
        type=click.Choice(SCHED_NAMES),
        default=_BOEP["schedule"],
    ),
    click.Option(["--skip-batches"], type=int, default=_BOEP["skip_batches"]),
    click.Option(["--kron-rank"], type=int, default=_BOEP["kron_rank"]),
    click.Option(["--strip-width"], type=int, default=_BOEP["strip_width"]),
    click.Option(["--polar-steps"], type=int, default=_BOEP["polar_steps"]),
    click.Option(["--tied-cap"], type=float, default=_BOEP["tied_cap"]),
    click.Option(["--ada-ns"], is_flag=True),
    click.Option(["--kacz-rows"], type=int, default=0),
    click.Option(["--kacz-iters"], type=int, default=_BOEP["kacz_iters"]),
    click.Option(["--kacz-vel"], type=float, default=_BOEP["kacz_vel"]),
    click.Option(["--metric-gs"], is_flag=True),
    click.Option(["--secant"], type=float, default=_BOEP["secant"]),
    click.Option(["--layers"], type=int, default=None),
    click.Option(["--width"], type=int, default=None),
    click.Option(["--heads"], type=int, default=None),
    click.Option(["--kv-heads"], type=int, default=None),
    click.Option(["--head-dim"], type=int, default=None),
    click.Option(["--ff"], type=int, default=None),
    click.Option(["--experts"], type=int, default=None),
    click.Option(["--top-k"], type=int, default=None),
    click.Option(["--shortlist-k"], type=int, default=_BOEP["shortlist_k"]),
    click.Option(["--seed"], type=int, default=None),
    click.Option(["--save"], default=None),
    click.Option(["--load"], default=None),
]

_RENAME = {
    "save": "save_path",
    "load": "load_path",
    "heads": "q_heads",
    "ff": "ff_dim",
}


def _runcmd(**opts: object) -> None:
    preset = str(opts.pop("preset"))
    mapped = {_RENAME.get(k, k): v for k, v in opts.items()}
    runner = cast("Callable[..., dict[str, float]]", _ext().train_boep)
    report = runner(preset, **mapped)
    print(json.dumps(report, sort_keys=True))


_cmd = click.Command(name="train", params=_CLI_PARAMS, callback=_runcmd)


def _cli(argv: Sequence[str] | None = None) -> int:
    try:
        _cmd.main(args=list(argv) if argv is not None else None, standalone_mode=False)
    except click.exceptions.Exit as exc:
        return int(exc.exit_code or 0)
    return 0
