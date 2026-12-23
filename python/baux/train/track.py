"""Ecosystem-native logging (`logging`/`rich`) and tracking (`trackio`/`wandb`/TB)."""

from __future__ import annotations

import importlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, Self, cast

from .profile import StepProfile

_LOG = logging.getLogger("baux.train")


class _Sink(Protocol):
    def log(self, metrics: dict[str, float], *, step: int) -> object: ...
    def add_scalar(self, tag: str, val: float, step: int) -> object: ...
    def log_metrics(self, metrics: dict[str, float], step: int) -> object: ...
    def flush(self) -> object: ...
    def finish(self) -> object: ...
    def close(self) -> object: ...
    def end_run(self) -> object: ...


def _gitrev() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except OSError:
        return "unknown"
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _richhandler() -> logging.Handler | None:
    try:
        mod = importlib.import_module("rich.logging")
    except ImportError:
        return None
    return mod.RichHandler(show_path=False, markup=False)


def setup_log(tag: str = "baux") -> logging.Logger:
    """Configure `baux.train` logger (`RichHandler` on TTY, tagged lines on Modal)."""
    if not _LOG.handlers:
        _LOG.setLevel(logging.INFO)
        _LOG.propagate = False
        if sys.stderr.isatty() and (rh := _richhandler()) is not None:
            handler = rh
        else:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter(f"[{tag}] %(message)s"))
        _LOG.addHandler(handler)
    return _LOG


def _openwb(mod_name: str, name: str, project: str, cfg: dict[str, object]) -> object:
    try:
        mod = importlib.import_module(mod_name)
    except ImportError:
        return None
    return mod.init(project=project, name=name, config=cfg)


def _opentb(run_dir: Path) -> object:
    for mod_name in ("torch.utils.tensorboard", "tensorboardX"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        return mod.SummaryWriter(log_dir=str(run_dir))
    return None


def _openmlflow(name: str, cfg: dict[str, object]) -> object:
    try:
        mlf = importlib.import_module("mlflow")
    except ImportError:
        return None
    mlf.start_run(run_name=name)
    mlf.log_params({k: str(v)[:250] for k, v in cfg.items()})
    return mlf


def _resolvebackends(backends: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(backends, str):
        if backends == "auto":
            out = ["local"]
            if os.environ.get("WANDB_API_KEY"):
                out.append("wandb")
            return tuple(out)
        return (backends,)
    return tuple(str(b) for b in backends)


def _writeparquet(rows: list[dict[str, object]], dst: Path) -> None:
    if not rows:
        return
    try:
        pd = importlib.import_module("pandas")
    except ImportError:
        return
    try:
        pd.DataFrame(rows).to_parquet(dst, index=False)
    except (ImportError, OSError, ValueError):
        return


def _emitsink(kind: str, sink: _Sink, clean: dict[str, float], step: int) -> None:
    if kind in ("wandb", "trackio", "custom"):
        sink.log(clean, step=step)
    elif kind == "tensorboard":
        for k, v in clean.items():
            sink.add_scalar(k, v, step)
    elif kind == "mlflow":
        sink.log_metrics(clean, step=step)


class Run:
    """Self-describing training run writing open files + optional ecosystem trackers."""

    def __init__(
        self,
        name: str,
        config: Mapping[str, object],
        run_dir: Path,
        sinks: list[tuple[str, _Sink]],
        logger: logging.Logger,
    ) -> None:
        self.name = name
        self.run_dir = run_dir
        self._sinks = sinks
        self._log = logger
        self._rows: list[dict[str, object]] = []
        self._t0 = time.monotonic()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": name,
            "started_unix": time.time(),
            "rev": _gitrev(),
            "host": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "config": dict(config),
        }
        (self.run_dir / "config.json").write_text(
            json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8"
        )
        self._jsonl = (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8")

    def log(self, metrics: Mapping[str, float | int], *, step: int) -> None:
        """Record scalar metrics to `metrics.jsonl`, logger, and active trackers."""
        row: dict[str, object] = {
            "step": int(step),
            "wall_s": round(time.monotonic() - self._t0, 3),
        }
        clean = {str(k): float(v) for k, v in metrics.items()}
        row.update(clean)
        self._rows.append(row)
        self._jsonl.write(json.dumps(row) + "\n")
        self._jsonl.flush()
        for kind, sink in self._sinks:
            _emitsink(kind, sink, clean, int(step))
        pairs = " ".join(f"{k}={v:.4g}" for k, v in clean.items())
        self._log.info("step=%d %s", int(step), pairs)

    def log_profile(self, prof: StepProfile, *, step: int = 0) -> Path:
        """Save Kineto/Perfetto trace + JSON summary and emit top bottlenecks."""
        trace = prof.save_trace(self.run_dir / "profile.pt.trace.json.gz")
        rows = prof.summary()
        (self.run_dir / "profile.json").write_text(
            json.dumps(
                {
                    "target": prof.target,
                    "wall_ms": prof.wall_ms,
                    "gpu_ms": prof.gpu_ms,
                    "kernels": rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        max_sp = max((int(r["spills"]) for r in rows), default=0)
        self.log(
            {
                "perf/gpu_ms": prof.gpu_ms,
                "perf/wall_ms": prof.wall_ms,
                "perf/spills": float(max_sp),
            },
            step=step,
        )
        self._log.info("\n%s", prof.table(limit=10))
        return trace

    def flush(self) -> None:
        """Compact collected metrics to `metrics.parquet` and flush trackers."""
        self._jsonl.flush()
        _writeparquet(self._rows, self.run_dir / "metrics.parquet")
        for kind, sink in self._sinks:
            if kind == "tensorboard":
                sink.flush()

    def close(self) -> None:
        """Finalize Parquet export and cleanly close all tracker sinks."""
        self.flush()
        self._jsonl.close()
        for kind, sink in self._sinks:
            if kind in ("wandb", "trackio"):
                sink.finish()
            elif kind == "tensorboard":
                sink.close()
            elif kind == "mlflow":
                sink.end_run()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _opensink(
    kind: str, name: str, project: str, cfg: dict[str, object], run_dir: Path
) -> object:
    if kind in ("wandb", "trackio"):
        return _openwb(kind, name, project, cfg)
    if kind == "tensorboard":
        return _opentb(run_dir)
    if kind == "mlflow":
        return _openmlflow(name, cfg)
    return None


def open_run(
    name: str,
    config: Mapping[str, object],
    *,
    root: str | Path = ".cache/baux/runs",
    project: str = "baux",
    backends: str | Sequence[str] = "auto",
    tracker: object = None,
) -> Run:
    """Open an ecosystem-native run (`local`/`trackio`/`wandb`/`tb`/`mlflow`)."""
    run_dir = Path(root) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(config)
    sinks: list[tuple[str, _Sink]] = []
    if tracker is not None:
        sinks.append(("custom", cast("_Sink", tracker)))
    sinks.extend(
        (name_b, cast("_Sink", s))
        for name_b in _resolvebackends(backends)
        if (s := _opensink(name_b, name, project, cfg, run_dir)) is not None
    )
    return Run(name, cfg, run_dir, sinks, setup_log(name))
