import sys
import tomllib
import types
from pathlib import Path

import pytest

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


def _ops():
    import sys

    ops = str(ROOT / "admin/ops")
    if ops not in sys.path:
        sys.path.insert(0, ops)


def test_wheelcache(tmp_path):
    source = (ROOT / "admin/ops/modal_build.py").read_text()
    start = source.index("def _cachedwheel")
    end = source.index("def _repairwheel")
    scope = {"ARTIFACTS": tmp_path, "Path": Path}
    exec(source[start:end], scope)  # noqa: S102
    cached = scope["_cachedwheel"]
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "x.whl").write_bytes(b"w")
    assert cached("want") is None
    (tmp_path / "want").mkdir()
    (tmp_path / "want" / "y.whl").write_bytes(b"w")
    assert cached("want") == "want/y.whl"


def _tree(root):
    for rel in (
        "BUCK",
        ".buckconfig",
        "admin/pins.json",
        "admin/buck2/cuda/cuda.bcfg",
        "admin/toolchains/rust.bzl",
        "admin/toolchains/cxx.bzl",
        "admin/buck2/reindeer_rules.bzl",
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x")


def test_srchash(tmp_path):
    _ops()
    from modal_spec import gpu_sm, source_hashes

    _tree(tmp_path)
    (tmp_path / "rust/crates/fbt").mkdir(parents=True)
    (tmp_path / "rust/crates/fbt/lib.rs").write_text("a")
    (tmp_path / "admin/ops").mkdir(parents=True)
    (tmp_path / "admin/ops/boep_build.py").write_text("a")
    first = source_hashes(tmp_path)
    (tmp_path / "rust/crates/fbt/lib.rs").write_text("b")
    second = source_hashes(tmp_path)
    assert second != first
    (tmp_path / "admin/ops/boep_build.py").write_text("b")
    assert source_hashes(tmp_path) != second
    assert gpu_sm("H100") == 90
    assert gpu_sm("B200") == 100
    assert gpu_sm("A100-80GB") == 80
    assert gpu_sm("L4") == 89
    with pytest.raises(ValueError):
        gpu_sm("T4")


def _block(source, name):
    start = source.rindex("@app.function", 0, source.index(f"def {name}("))
    return source[start : source.index(f"def {name}(")]


def test_modalwire():
    build = (ROOT / "admin/ops/modal_build.py").read_text()
    boep = (ROOT / "admin/ops/modal_boep.py").read_text()
    for text in (build, boep):
        for vol in ("baux-buck-cache-v2", "baux-cubins-v2", "baux-cuda-bins-v2"):
            assert f'"{vol}"' in text
        assert "BUILD_IGNORED" not in text
    assert '"--sm", "90"' not in (ROOT / "admin/ops/boep_build.py").read_text()
    for name in ("full_parity", "topk_parity"):
        block = _block(build, name)
        assert "image=runtime_image" in block
        assert 'gpu="L4"' not in block
        assert "buck2w" not in block
    assert (
        "buck2w"
        not in build[build.index("def _tilerun") : build.index("def _prebuilt")]
    )


class _Fake(types.ModuleType):
    """Stand-in `modal` whose objects accept any call and attribute access."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Fake(name)

    def __call__(self, *args, **kwargs):
        return self if not args or not callable(args[0]) else args[0]


def test_remoteimport(monkeypatch, tmp_path):
    fake = _Fake("modal")
    fake.is_local = lambda: False
    monkeypatch.setitem(sys.modules, "modal", fake)
    ops = ROOT / "admin/ops"
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(ops)])
    for name in ("cuda_env", "cuda_digest", "cuda_cmds", "modal_spec"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    # A container mounts only cuda_env.py beside the script, never the tree.
    (tmp_path / "cuda_env.py").write_text((ops / "cuda_env.py").read_text())
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("modal_build", "modal_boep"):
        text = (ops / f"{name}.py").read_text()
        scope = {"__file__": f"/root/{name}.py", "__name__": name}
        exec(compile(text, f"/root/{name}.py", "exec"), scope)  # noqa: S102
        assert scope["ROOT"] == Path("/opt/baux")
