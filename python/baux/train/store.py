"""SafeTensors serialization and atomic multi-step checkpoint store operations."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from .ffi import _ext
from .state import State

if TYPE_CHECKING:
    from ..baux_rust import _Arena

CheckpointSource = str | os.PathLike[str] | bytes | bytearray | memoryview


def dumps(state: State) -> bytes:
    """Serialize resident weights and optimizer state to SafeTensors bytes."""
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    return bytes(state._arena.save_bytes())


def _storeroot(path: Path) -> bool:
    """Return True when `path` names a store root instead of a single file."""
    return "{round}" not in str(path) and path.suffix != ".safetensors"


def checkpoints(root: str | os.PathLike[str]) -> list[int]:
    """Sorted step numbers with a complete checkpoint under `root`."""
    return [int(s) for s in _ext().checkpoint_steps(str(root))]


def latest_step(root: str | os.PathLike[str]) -> int | None:
    """Newest checkpointed step under `root`, or None when empty."""
    steps = checkpoints(root)
    return steps[-1] if steps else None


def rollback(root: str | os.PathLike[str], step: int) -> list[int]:
    """Delete every checkpoint after `step` under `root`; return removed steps."""
    return [int(s) for s in _ext().rollback(str(root), int(step))]


def save(state: State, path: str | os.PathLike[str], keep: int = 0) -> Path:
    """Atomically save a checkpoint file or checkpoint store step."""
    dst = Path(path)
    if _storeroot(dst):
        state._arena.save_store(str(dst), int(keep))
        return dst / str(int(state.step))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    tmp.write_bytes(dumps(state))
    tmp.replace(dst)
    return dst


def save_all(
    states: dict[str, State], path: str | os.PathLike[str], keep: int = 0
) -> Path:
    """Atomically save several model states as one composite checkpoint step."""
    if not states:
        raise ValueError("save_all requires at least one state")
    steps = {int(s.step) for s in states.values()}
    if len(steps) != 1:
        raise ValueError(f"save_all states must share one step, got {sorted(steps)}")
    step_no = steps.pop()
    _ext().save_states(
        [(name, s._arena) for name, s in states.items()], str(path), step_no, int(keep)
    )
    return Path(path) / str(step_no)


def _fromarena(state: State, next_arena: _Arena) -> State:
    restored_step = int(next_arena.step_count)
    return replace(
        state,
        step=restored_step,
        lr_scale=state.optimizer.schedule(max(restored_step, 1), state.steps),
        _arena=next_arena,
    )


def _loadraw(state: State, raw: bytes) -> State:
    if not raw:
        raise ValueError("safetensors checkpoint is empty")
    return _fromarena(state, state._arena.load_bytes(raw))


def load(state: State, source: CheckpointSource) -> State:
    """Restore a checkpoint from bytes, a file, or a checkpoint store root."""
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    if isinstance(source, (str, os.PathLike)):
        src = Path(source)
        if src.is_dir():
            new_arena, _found = state._arena.load_store(str(src), None)
            return _fromarena(state, new_arena)
        raw = src.read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
    else:
        raise TypeError(f"expected path or bytes-like object, got {type(source)!r}")
    return _loadraw(state, raw)


def load_all(
    templates: dict[str, State],
    source: str | os.PathLike[str],
    step: int | None = None,
) -> dict[str, State]:
    """Restore a composite checkpoint into donated template states."""
    for template in templates.values():
        if not isinstance(template, State):
            raise TypeError(f"expected fbt.State, got {type(template)!r}")
    loaded = _ext().load_states(
        [(name, t._arena) for name, t in templates.items()], str(source), step
    )
    return {name: _fromarena(templates[name], arena) for name, arena in loaded}
