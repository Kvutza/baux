"""Unit tests for admin/tools/verify_seals.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_seals() -> Any:
    path = REPO_ROOT / "admin/tools/verify_seals.py"
    spec = importlib.util.spec_from_file_location("verify_seals", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_webgpu() -> None:
    mod = load_seals()
    src = """
    unsafe extern "C" {
        pub fn bauxgpu_available() -> i32;
        pub fn bauxgpu_device_posterior(
            queries: usize,
            scale: f32,
            flag: i32,
            ptr: *mut f32,
        ) -> i32;
        pub fn bauxgpu_void(x: f64);
    }
    """
    sigs = mod.scan_rust(src)
    assert sigs["bauxgpu_available"] == "i"
    assert sigs["bauxgpu_device_posterior"] == "iifii"
    assert sigs["bauxgpu_void"] == "vd"


def test_lean() -> None:
    mod = load_seals()
    clean = """
    -- contains sorry and axiom inside line comment
    /- nested /- axiom -/ sorry inside block comment -/
    def msg : String := "axiom sorry admit"
    theorem ok : True := trivial
    """
    assert mod.lean_holes(clean) == []

    dirty = "theorem broken : False := by sorry\n"
    assert mod.lean_holes(dirty) == [(1, "sorry")]


def test_repo() -> None:
    mod = load_seals()
    mod.verify_all(REPO_ROOT, strict_extraction=False)
