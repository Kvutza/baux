from __future__ import annotations

import baux
import pytest


def test_capabilities():
    rows = baux.capabilities()
    assert [row.name for row in rows] == ["cpu", "cuda", "metal", "webgpu"]
    assert "opencl" not in [row.name for row in rows]
    assert rows[0].available
    assert "posterior" in rows[0].direct_operations
    for row in rows:
        if row.compiled and row.name in ("metal", "cuda", "webgpu"):
            assert "device_posterior" in row.direct_operations
            assert "device_posterior" not in row.host_operations
        else:
            assert "device_posterior" in row.missing_operations
    for row in rows:
        if not row.compiled:
            assert row.available is False
            assert not row.direct_operations
            assert not row.fallback_operations
            assert row.reason
        elif row.name != "cpu":
            assert row.available is None
        if row.name in ("metal", "webgpu") and row.compiled:
            assert "posterior_draw" in row.fallback_operations
        if row.name == "cuda" and row.compiled:
            assert "posterior_draw" in row.direct_operations
            assert "posterior_draw" in row.host_operations
    assert all(isinstance(row.array_frameworks, tuple) for row in rows)


def test_immutable():
    row = baux.capabilities()[0]
    with pytest.raises(AttributeError):
        row.available = False


def test_native():
    from baux import bx

    for public, native in zip(baux.capabilities(), bx.capabilities(), strict=True):
        actual = dict.fromkeys(public.direct_operations, "direct")
        actual.update(dict.fromkeys(public.fallback_operations, "fallback"))
        actual.update(dict.fromkeys(public.missing_operations, "missing"))
        assert actual == native["operations"]
        assert public.compiled == native["compiled"]


def test_imports():
    import os
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, baux; baux.capabilities(); "
                "assert not {'torch', 'jax'} & sys.modules.keys()"
            ),
        ],
        env=os.environ.copy(),
        check=True,
    )
