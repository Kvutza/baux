import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_bundle():
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())
    build = (ROOT / "BUCK").read_text()
    for member in workspace["workspace"]["members"]:
        if member.startswith("rust/crates/cuda"):
            continue
        if member.startswith("rust/crates/"):
            assert f'"//{member}:' in build
    assert '"cuda": "//rust/crates/cuda:source"' in build
    rule = (ROOT / "admin/buck2/cuda/defs.bzl").read_text()
    assert "for key, label in sources.items()" in rule


def test_atomic():
    source = (ROOT / "admin/buck2/cuda/defs.bzl").read_text(encoding="utf-8")
    # Source-tree digest is computed deterministically (sorted, hashed)
    # before packaging into the wheel.
    assert "sort -z" in source
    assert "sha256sum" in source
    assert "python3 --version | grep -q" in source


def test_abi():
    source = (ROOT / "admin/buck2/cuda/defs.bzl").read_text()
    assert "--python-abi" in source
    assert "--python-requires" in source
    assert "manylinux_2_28_x86_64" in source
    assert "prelude//os/constraints:linux" in source
    assert "prelude//cpu/constraints:x86_64" in source


def test_storage():
    source = (ROOT / "admin/ops/modal_build.py").read_text()
    assert '(WORK / "buck-out").symlink_to' not in source
    assert '(WORK / ".buck2-tools").symlink_to' in source
    assert 'Path("admin/ops/modal_build.py")' in source
    assert source.index('.apt_install("patchelf")') < source.index(".add_local_dir(")


def test_validation():
    source = (ROOT / "admin/ops/modal_build.py").read_text()
    assert '"--no-deps"' not in source
    assert '"pip", "check"' in source
    assert '"assert row.available, row.reason"' in source
    assert '"auditwheel"' in source
    assert '"manylinux_2_28_x86_64"' in source
