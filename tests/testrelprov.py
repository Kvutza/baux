from __future__ import annotations

import io
import json
import struct
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest
from click.testing import CliRunner
from tools import release
from tools.release_provenance import (
    PLATFORM_TAGS,
    PYTHON_ABIS,
    git,
    main,
    resolve_release,
    verify_checkout,
    verify_wheels,
)


@pytest.fixture
def repository(tmp_path):
    git(tmp_path, "init")
    git(tmp_path, "config", "user.name", "Release test")
    git(tmp_path, "config", "user.email", "release@example.invalid")
    (tmp_path / "Cargo.toml").write_text('[workspace.package]\nversion = "1.2.3"\n')
    for directory in ("rust/crates/cuda", "rust/crates/cuda/device"):
        package = tmp_path / directory
        package.mkdir(parents=True, exist_ok=True)
        (package / "Cargo.toml").write_text('[package]\nversion = "1.2.3"\n')
    (tmp_path / ".buckconfig").write_text("[baux]\nrelease_version = 1.2.3\n")
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n')
    (tmp_path / "python/baux").mkdir(parents=True)
    (tmp_path / "python/baux/__init__.py").write_text('return "1.2.3"\n')
    (tmp_path / "admin/buck2/cuda").mkdir(parents=True)
    (tmp_path / "admin/buck2/cuda/defs.bzl").write_text(
        'read_config("baux", "release_version", "1.2.3")\n'
    )
    (tmp_path / "admin/targets.bzl").write_text('"version": "1.2.3",\n')
    (tmp_path / "BUCK").write_text('read_config("baux", "release_version", "1.2.3")\n')
    (tmp_path / "MODULE.bazel").write_text(
        'module(\n    name = "baux",\n    version = "1.2.3",\n)\n'
    )
    (tmp_path / "BUILD.bazel").write_text(
        'py_wheel(\n    name = "wheel",\n    version = "1.2.3",\n)\n'
    )
    (tmp_path / "rust/crates/cuda/BUCK").write_text('"CARGO_PKG_VERSION", "1.2.3"\n')
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "release source")
    git(tmp_path, "tag", "v1.2.3")
    return tmp_path


def test_001(repository):
    commit = resolve_release(repository, "v1.2.3")
    git(repository, "commit", "--allow-empty", "-m", "later development")
    assert resolve_release(repository, "v1.2.3") == commit
    with pytest.raises(ValueError, match="checkout"):
        verify_checkout(repository, "v1.2.3", commit)
    git(repository, "switch", "--detach", commit)
    verify_checkout(repository, "v1.2.3", commit)


def test_002(repository):
    commit = resolve_release(repository, "v1.2.3")
    (repository / "Cargo.toml").write_text("changed")
    with pytest.raises(ValueError, match="modified tracked"):
        verify_checkout(repository, "v1.2.3", commit)
    git(repository, "commit", "--allow-empty", "-m", "later commit")
    git(repository, "tag", "-f", "v1.2.3")
    with pytest.raises(ValueError, match="tag moved"):
        verify_checkout(repository, "v1.2.3", commit)


def test_003(repository):
    git(repository, "tag", "v9.9.9")
    with pytest.raises(ValueError, match="package versions"):
        resolve_release(repository, "v9.9.9")
    with pytest.raises(subprocess.CalledProcessError):
        resolve_release(repository, "v0.0.0")
    with pytest.raises(ValueError, match="release tag"):
        resolve_release(repository, "main")


def test_004(repository):
    git(repository, "tag", "-f", "-a", "v1.2.3", "-m", "release")
    assert resolve_release(repository, "v1.2.3") == git(repository, "rev-parse", "HEAD")


def write_wheel(directory, version, abi, platform_tag, metadata_version=None):
    wheel = directory / f"baux-{version}-{abi}-{abi}-{platform_tag}.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            f"baux-{version}.dist-info/METADATA",
            f"Name: baux\nVersion: {metadata_version or version}\n",
        )
    return wheel


@pytest.mark.parametrize("version", ["1.2.3", "9.9.9"])
def test_005(tmp_path, version):
    for abi in PYTHON_ABIS:
        write_wheel(
            tmp_path,
            "1.2.3",
            abi,
            "macosx_11_0_arm64",
            metadata_version=version,
        )
    if version == "1.2.3":
        verify_wheels(tmp_path, "1.2.3", ("macosx_11_0_arm64",))
    else:
        with pytest.raises(ValueError, match="metadata"):
            verify_wheels(tmp_path, "1.2.3", ("macosx_11_0_arm64",))
    with pytest.raises(ValueError, match="expected set"):
        verify_wheels(tmp_path, "2.0.0", ("macosx_11_0_arm64",))


def test_006(tmp_path):
    with pytest.raises(ValueError, match="no release wheels"):
        verify_wheels(tmp_path, "1.2.3")


def test_007(tmp_path):
    for platform_tag in PLATFORM_TAGS:
        for abi in PYTHON_ABIS:
            write_wheel(tmp_path, "1.2.3", abi, platform_tag)
    verify_wheels(tmp_path, "1.2.3")
    dropped = PLATFORM_TAGS[0]
    (tmp_path / f"baux-1.2.3-cp314-cp314-{dropped}.whl").unlink()
    with pytest.raises(ValueError, match=dropped):
        verify_wheels(tmp_path, "1.2.3")


def test_command(repository, monkeypatch):
    monkeypatch.chdir(repository)
    runner = CliRunner()
    commit = resolve_release(repository, "v1.2.3")
    result = runner.invoke(main, ["v1.2.3", "--commit", commit])
    assert result.exit_code == 0, result.output
    assert result.output == f"tag=v1.2.3\ncommit={commit}\n"
    result = runner.invoke(main, ["main"])
    assert result.exit_code == 1
    assert "release tag" in result.output
    result = runner.invoke(main, ["v1.2.3", "--commit", "0" * 40])
    assert result.exit_code == 1
    assert "tag moved" in result.output


@pytest.fixture
def staged_release(tmp_path):
    version = "1.2.3"
    identity = {"version": version, "revision": "1" * 40}
    for tag in release.RELEASE_PLATFORMS:
        for abi in PYTHON_ABIS:
            write_wheel(tmp_path, version, abi, tag)
    crate = tmp_path / f"baux-{version}.crate"
    manifest = (
        b'[package]\nname = "baux"\nversion = "1.2.3"\n'
        b"[target.'cfg(unix)'.dev-dependencies]\n"
        b'other = { package = "rand", version = "0.8", default-features = false }\n'
    )
    with tarfile.open(crate, "w:gz") as archive:
        info = tarfile.TarInfo(f"baux-{version}/Cargo.toml")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    hashes = release.artifact_hashes(tmp_path, version)
    (tmp_path / "manifest.json").write_text(
        json.dumps(release.bundle_manifest(identity, hashes))
    )
    return identity, crate, hashes


def test_linux(staged_release):
    identity, crate, _ = staged_release
    next(crate.parent.glob("*manylinux*.whl")).unlink()
    with pytest.raises(ValueError, match="expected set"):
        release.verify_bundle(crate.parent, identity)


def test_tamper(staged_release, monkeypatch):
    identity, crate, _ = staged_release
    wheel = next(crate.parent.glob("*.whl"))
    with wheel.open("ab") as stream:
        stream.write(b"changed")

    def no_network(*args, **kwargs):
        pytest.fail("an unverified bundle reached the network")

    monkeypatch.setattr(release, "registry_read", no_network)
    with pytest.raises(ValueError, match="hash mismatch"):
        release.publish(crate.parent, identity)


def test_retry(staged_release, monkeypatch):
    identity, crate, hashes = staged_release
    wheel = next(crate.parent.glob("*.whl"))
    index = {"vers": identity["version"], "cksum": hashes[crate.name], "yanked": False}
    pypi = {
        "urls": [{"filename": wheel.name, "digests": {"sha256": hashes[wheel.name]}}]
    }
    monkeypatch.setattr(
        release,
        "registry_read",
        lambda url, **_: json.dumps(index if "index.crates.io" in url else pypi),
    )
    monkeypatch.setenv("UV_PUBLISH_TOKEN", "fake-token")
    monkeypatch.setenv("UV_PUBLISH_URL", "https://example.invalid")

    def upload(command, *, env, check):
        assert check
        assert command[:7] == [
            "uv",
            "--no-config",
            "publish",
            "--trusted-publishing",
            "never",
            "--publish-url",
            "https://upload.pypi.org/legacy/",
        ]
        assert {path.name for path in crate.parent.glob("*.whl") if path != wheel} == {
            Path(path).name for path in command[7:]
        }
        assert env["UV_PUBLISH_TOKEN"] == "fake-token"
        assert "UV_PUBLISH_URL" not in env

    monkeypatch.setattr(release.subprocess, "run", upload)
    release.publish(crate.parent, identity)


def test_wire(staged_release, monkeypatch):
    identity, crate, _ = staged_release
    metadata = release.crate_metadata(
        release.crate_manifest(crate, identity["version"])
    )
    (dependency,) = metadata["deps"]
    assert (dependency["name"], dependency["explicit_name_in_toml"]) == (
        "rand",
        "other",
    )
    assert dependency["kind"] == "dev"
    assert dependency["target"] == "cfg(unix)"
    assert dependency["default_features"] is False

    def receive(request, *, timeout):
        assert request.get_method() == "PUT"
        assert request.full_url == "https://crates.io/api/v1/crates/new"
        assert request.headers["Authorization"] == "fake-token"
        body = request.data
        (header_size,) = struct.unpack_from("<I", body)
        assert json.loads(body[4 : 4 + header_size]) == metadata
        (payload_size,) = struct.unpack_from("<I", body, 4 + header_size)
        payload = body[8 + header_size :]
        assert payload_size == len(payload)
        assert payload == crate.read_bytes()
        return io.BytesIO(b'{"ok": true}')

    monkeypatch.setattr(release, "open_registry", receive)
    release.upload_crate(crate, metadata, "fake-token")
