"""Lazy submodule attribute lookup with helpful optional-extra hints."""

from __future__ import annotations

import importlib
from collections.abc import Mapping

_EXTRA_HINTS: dict[str, str] = {
    "optree": "compiler",
    "jax": "compiler",
    "jaxlib": "compiler",
    "iree": "compiler",
    "tvm": "compiler",
    "ax": "ax",
    "botorch": "botorch",
    "optuna": "optuna",
    "torch": "gp",
    "gpytorch": "gp",
    "scipy": "gp",
}


def module_attr(name: str, namespace: Mapping[str, object]) -> object:
    """Resolve a lazy attribute listed in `namespace['_LAZY_ATTRS']`."""
    lazy_map = namespace["_LAZY_ATTRS"]
    if not isinstance(lazy_map, Mapping):
        raise AttributeError(
            f"module {namespace['__name__']!r} has no attribute {name!r}"
        )
    spec = lazy_map.get(name)
    if spec is None:
        raise AttributeError(
            f"module {namespace['__name__']!r} has no attribute {name!r}"
        )
    rel_module, attr_name = spec
    pkg = namespace["__package__"]
    pkg_name = pkg if isinstance(pkg, str) else None
    try:
        module = importlib.import_module(rel_module, pkg_name)
        return module if attr_name == "" else getattr(module, attr_name)
    except ModuleNotFoundError as e:
        missing = (e.name or "").split(".")[0]
        extra = _EXTRA_HINTS.get(missing, "integrations")
        raise ModuleNotFoundError(
            f"{e}. Install extras via `pip install 'baux[{extra}]'`."
        ) from e
