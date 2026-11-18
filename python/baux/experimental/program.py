"""Structured calls to verified StableHLO programs.

References
----------
OpenXLA, StableHLO specification: https://openxla.org/stablehlo/spec
OpTree, tree operations: https://optree.readthedocs.io/en/stable/api.html

Compilation specializes tensor shapes and dtypes. Transfers are explicit through
``put`` and ``get``; calls accept resident buffers and return resident buffers.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from typing import TYPE_CHECKING, Literal

import numpy as np

from . import _program
from ._resident import ModelInvocation, ModelOutput, ResidentModel
from ._tensor import Buffer, TensorSpec, _check, _flatten, _spec, register

if TYPE_CHECKING:
    from ..baux_rust import NativeBuffer, NativePending, Program


class Executable:
    """A compiled structured function; state is passed and returned explicitly."""

    def __init__(
        self,
        native: Program,
        inputs: object,
        outputs: object,
        engine: _program.Native,
    ) -> None:
        self.native = native
        ins, self._intree = _flatten(inputs)
        outs, self._outtree = _flatten(outputs)
        self._inputs = tuple(map(_spec, ins))
        self._outputs = tuple(map(_spec, outs))
        self._engine = engine

    def put(self, tree: object) -> object:
        """Upload host tensors, preserving tree structure and dtype."""
        leaves, structure = _flatten(tree)
        if structure != self._intree:
            raise ValueError("input tree does not match the compiled signature")
        _check(leaves, self._inputs)
        arrays: list[np.ndarray] = []
        for value in leaves:
            if not isinstance(value, np.ndarray):
                raise TypeError(
                    "put accepts NumPy tensors; device inputs must already be buffers"
                )
            arrays.append(value)
        return structure.unflatten(
            [
                Buffer(
                    self._engine, self._engine.put(np.array(x, copy=True, order="C"))
                )
                for x in arrays
            ]
        )

    def get(self, tree: object) -> object:
        """Wait for results and copy resident tensors to host arrays."""
        leaves, structure = _flatten(tree)
        buffers = self._owned(leaves)
        return structure.unflatten([self._engine.get(x._value) for x in buffers])

    def _owned(self, leaves: list[object]) -> list[Buffer]:
        owned: list[Buffer] = []
        for x in leaves:
            if not isinstance(x, Buffer) or x._owner is not self._engine:
                raise ValueError("buffers must belong to this executable")
            owned.append(x)
        return owned

    def __call__(self, tree: object) -> object:
        """Execute on resident inputs and reconstruct the structured results."""
        return self._results(self._engine.run(self._arguments(tree)))

    def _arguments(self, tree: object) -> list[NativeBuffer]:
        leaves, structure = _flatten(tree)
        if structure != self._intree:
            raise ValueError("input tree does not match the compiled signature")
        buffers = self._owned(leaves)
        _check(buffers, self._inputs)
        return [x._value for x in buffers]

    def _results(self, results: list[NativeBuffer]) -> object:
        _check(results, self._outputs)
        return self._outtree.unflatten([Buffer(self._engine, x) for x in results])

    def submit(self, tree: object) -> Invocation:
        """Queue backend work; no host readback or waiting in this call."""
        return Invocation(self, self._engine.submit(self._arguments(tree)))


class Invocation:
    """Single-consumer completion; dropping it does not cancel queued work."""

    def __init__(self, executable: Executable, pending: NativePending) -> None:
        self._executable = executable
        self._pending = pending

    def ready(self) -> bool:
        """Whether resident results are available, without transferring them."""
        return self._pending.ready()

    def wait(self) -> object:
        """Consume completion, releasing the GIL while native work runs."""
        return self._executable._results(self._pending.wait())

    def __await__(self) -> Generator[object, None, object]:
        import asyncio

        return asyncio.to_thread(self.wait).__await__()


def compile(
    source: str | Callable[..., object],
    inputs: object,
    outputs: object = None,
    *,
    backend: Literal["iree", "tvm", "xla"] = "iree",
    device: str = "cpu",
    entry: str = "main",
) -> Executable:
    """Compile StableHLO with a checked structured tensor signature.

    Parameters
    ----------
    source : str or callable
        StableHLO text, or a JAX-traceable function taking one tensor tree and
        returning one tensor tree. Callable output specifications are inferred.
    inputs : tree of TensorSpec
        Static tensor shapes and dtypes in OpTree's deterministic leaf order.
    outputs : tree of TensorSpec, optional
        Required for source text; must be omitted for a callable.
    backend : {"iree", "tvm", "xla"}, optional
        Native compiler/runtime. Defaults to IREE. TVM uses TIR/Relax and LLVM;
        XLA uses the bundled PJRT CPU plugin. No backend fallback is performed.
    device : {"cpu", "metal"}, optional
        Execution device. Defaults to CPU. Metal is supported by IREE; the
        native StableHLO TVM and XLA compilation paths currently target CPU.
    entry : str, optional
        Exported function name. Defaults to ``main``; callables and XLA require
        that name.

    Returns
    -------
    Executable
        Owner of the compiled session and structured tensor signature. Upload
        with ``put``, execute synchronously by calling it or asynchronously with
        ``submit``, and explicitly copy results to the host with ``get``.

    Raises
    ------
    ValueError
        Invalid signature, source, entry, backend or device selection.
    RuntimeError
        Native compilation or runtime initialization fails.

    Notes
    -----
    Compilation is synchronous and does not upload model inputs. Buffers and
    pending calls retain the native session. A submitted call retains inputs
    until completion; dropping its completion object does not cancel work.
    Supported operations and floating-point results depend on the compiler.
    Successful compilation alone does not establish model numerical parity.

    Examples
    --------
    >>> import numpy as np
    >>> spec = TensorSpec((4,), "float32")
    >>> program = compile(lambda x: x + x, spec, backend="tvm")
    >>> values = program.put(np.arange(4, dtype=np.float32))
    >>> program.get(program(values)).tolist()
    [0.0, 2.0, 4.0, 6.0]

    See Also
    --------
    Fbt : Experimental compiler-visible model graph.
    ResidentModel : Native Metal model execution and parameter export.
    """
    from .. import baux_rust

    if callable(source):
        from ._trace import lower

        if outputs is not None or entry != "main":
            raise ValueError("callable programs infer outputs and use entry main")
        source, outputs = lower(source, inputs)
    ins, _ = _flatten(inputs)
    outs, _ = _flatten(outputs)
    in_specs, out_specs = tuple(map(_spec, ins)), tuple(map(_spec, outs))
    native = baux_rust.Program(
        source,
        [(x.shape, x.dtype) for x in in_specs],
        [(x.shape, x.dtype) for x in out_specs],
        entry=entry,
    )
    _program.verify(native)
    engine = _program.create(native, backend, device)
    return Executable(native, inputs, outputs, engine)


__all__ = [
    "Buffer",
    "Executable",
    "Invocation",
    "ModelInvocation",
    "ModelOutput",
    "ResidentModel",
    "TensorSpec",
    "compile",
    "register",
]
