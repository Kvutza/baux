"""Prepare and publish a local BAUX distribution from a JJ snapshot."""

from __future__ import annotations

import fcntl
import getpass
import hashlib
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import click

from .release_provenance import (
    PLATFORM_TAGS,
    git,
    verify_versions,
    verify_wheels,
)

RELEASE_PLATFORMS = PLATFORM_TAGS


def revision(root: Path) -> str:
    commit = subprocess.check_output(
        ["jj", "log", "-r", "@ & ~conflicts()", "--no-graph", "-T", "commit_id"],
        cwd=root,
        text=True,
    ).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("a conflict-free JJ workspace is required")
    return commit


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def crate_manifest(path: Path, version: str) -> dict:
    with tarfile.open(path, "r:gz") as archive:
        stream = archive.extractfile(f"baux-{version}/Cargo.toml")
        if stream is None:
            raise ValueError("crate has no Cargo manifest")
        manifest = tomllib.loads(stream.read().decode())
    package = manifest["package"]
    if (package["name"], package["version"]) != ("baux", version):
        raise ValueError("crate metadata disagrees with the release")
    return manifest


def artifact_hashes(bundle: Path, version: str) -> dict[str, str]:
    verify_wheels(bundle, version, RELEASE_PLATFORMS)
    crate = bundle / f"baux-{version}.crate"
    if sorted(bundle.glob("*.crate")) != [crate]:
        raise ValueError(f"expected exactly one {crate.name}")
    crate_manifest(crate, version)
    return {path.name: digest(path) for path in [*sorted(bundle.glob("*.whl")), crate]}


def package_crate(root: Path, commit: str, bundle: Path, version: str) -> None:
    # Cargo can generate a workspace lockfile. Package from the exported JJ
    # snapshot so it cannot touch the user's checkout or pick up ignored files.
    with tempfile.TemporaryDirectory(prefix="baux-crate-") as temp:
        source = Path(temp)
        with subprocess.Popen(
            ["git", "archive", commit], cwd=root, stdout=subprocess.PIPE
        ) as archive:
            subprocess.run(
                ["tar", "-xf", "-"], cwd=source, stdin=archive.stdout, check=True
            )
            if archive.wait():
                raise ValueError(f"could not export JJ revision {commit}")
        target = source / "target"
        subprocess.run(
            ["cargo", "package", "--package", "baux", "--target-dir", str(target)],
            cwd=source,
            check=True,
        )
        name = f"baux-{version}.crate"
        shutil.copyfile(target / "package" / name, bundle / name)


def _buildlocal(
    root: Path,
    commit: str,
    bundle: Path,
    version: str,
    linux: subprocess.Popen[bytes],
) -> None:
    package_crate(root, commit, bundle, version)
    subprocess.run(
        ["bash", "admin/tools/build-wheels", str(bundle)], cwd=root, check=True
    )
    if status := linux.wait():
        raise ValueError(f"Modal wheel build exited with status {status}")


def _stoplinux(linux: subprocess.Popen[bytes]) -> None:
    if linux.poll() is None:
        linux.terminate()


def _runbuilds(
    root: Path, commit: str, bundle: Path, version: str, source: Path
) -> None:
    cmd = [
        "modal",
        "run",
        "admin/tools/modal_release.py::build",
        "--source",
        str(source),
        "--output",
        str(bundle),
    ]
    with subprocess.Popen(cmd, cwd=root) as linux:
        try:
            _buildlocal(root, commit, bundle, version, linux)
        finally:
            _stoplinux(linux)


def prepare(root: Path, destination: Path, identity: dict[str, str]) -> None:
    version = identity["version"]
    commit = identity["revision"]
    if destination.exists():
        verify_bundle(destination, identity)
        return
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("release preparation requires an arm64 Mac and Modal")
    with tempfile.TemporaryDirectory(
        prefix=".prepare-", dir=destination.parent
    ) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        source = Path(temp) / "source.tar.gz"
        subprocess.run(
            ["git", "archive", "--format=tar.gz", "-o", str(source), commit],
            cwd=root,
            check=True,
        )
        _runbuilds(root, commit, bundle, version, source)
        if revision(root) != commit:
            raise ValueError(
                "JJ workspace changed during the build. Run ./baux release again."
            )
        artifacts = artifact_hashes(bundle, version)
        (bundle / "manifest.json").write_text(
            json.dumps(bundle_manifest(identity, artifacts), indent=2) + "\n"
        )
        bundle.rename(destination)


def bundle_manifest(identity: dict[str, str], artifacts: dict[str, str]) -> dict:
    return {**identity, "platforms": list(RELEASE_PLATFORMS), "sha256": artifacts}


def verify_bundle(bundle: Path, identity: dict[str, str]) -> dict[str, str]:
    manifest = bundle / "manifest.json"
    if not manifest.is_file():
        raise ValueError("no verified bundle for this revision. Run ./baux release.")
    artifacts = artifact_hashes(bundle, identity["version"])
    if json.loads(manifest.read_text()) != bundle_manifest(identity, artifacts):
        raise ValueError("release manifest or artifact hash mismatch")
    return artifacts


def _depentry(target: str | None, kind: str, alias: str, raw: object) -> dict:
    dep = {"version": raw} if isinstance(raw, str) else raw
    assert isinstance(dep, dict)
    if {"git", "path", "registry", "registry-index"} & dep.keys():
        raise ValueError(f"unsupported registry source for dependency {alias}")
    return {
        "name": dep.get("package", alias),
        "version_req": dep["version"],
        "features": dep.get("features", []),
        "optional": dep.get("optional", False),
        "default_features": dep.get("default-features", True),
        "target": target,
        "kind": kind,
        "registry": None,
        "explicit_name_in_toml": alias if "package" in dep else None,
    }


def _collectdeps(manifest: dict) -> list[dict]:
    tables_by_target = [(None, manifest), *manifest.get("target", {}).items()]
    kinds = (
        ("dependencies", "normal"),
        ("build-dependencies", "build"),
        ("dev-dependencies", "dev"),
    )
    return [
        _depentry(target, kind, alias, raw)
        for target, tables in tables_by_target
        for table, kind in kinds
        for alias, raw in tables.get(table, {}).items()
    ]


def crate_metadata(manifest: dict) -> dict:
    package = manifest["package"]
    dependencies = _collectdeps(manifest)
    if package.get("readme") or package.get("license-file"):
        raise ValueError("crate upload metadata requires support for the declared file")
    return {
        "name": package["name"],
        "vers": package["version"],
        "deps": dependencies,
        "features": manifest.get("features", {}),
        "rust_version": package.get("rust-version"),
        **{
            key: package[key]
            for key in (
                "authors",
                "description",
                "documentation",
                "homepage",
                "keywords",
                "categories",
                "license",
                "repository",
                "links",
            )
            if key in package
        },
    }


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_registry(request: Request, *, timeout: int):
    if request.type != "https":
        raise ValueError("registry requests require HTTPS")
    return build_opener(NoRedirect()).open(request, timeout=timeout)


def registry_read(url: str, *, missing: str | None = None) -> str:
    request = Request(url, headers={"User-Agent": "baux-release"})  # noqa: S310
    try:
        with open_registry(request, timeout=30) as response:
            return response.read().decode()
    except HTTPError as error:
        if error.code == 404 and missing is not None:
            return missing
        raise


def already_published(name: str, local: str, remote: str | None) -> bool:
    if remote is None:
        return False
    if remote != local:
        raise ValueError(f"registry already has different bytes for {name}")
    print(f"Already published: {name}", flush=True)
    return True


def credential(variable: str, registry: str) -> str:
    if value := os.environ.get(variable):
        return value
    if not sys.stdin.isatty():
        raise ValueError(
            f"set {variable} or run interactively to enter the {registry} token"
        )
    value = getpass.getpass(f"{registry} API token: ").strip()
    if not value:
        raise ValueError(f"missing {registry} API token")
    return value


def upload_crate(crate: Path, metadata: dict, token: str) -> None:
    header = json.dumps(metadata).encode()
    artifact = crate.read_bytes()
    body = (
        struct.pack("<I", len(header))
        + header
        + struct.pack("<I", len(artifact))
        + artifact
    )
    request = Request(
        "https://crates.io/api/v1/crates/new",
        data=body,
        method="PUT",
        headers={
            "Authorization": token,
            "Content-Type": "application/octet-stream",
            "Accept": "application/json",
            "User-Agent": "baux-release",
        },
    )
    with open_registry(request, timeout=90) as response:
        if json.load(response).get("errors"):
            raise ValueError("crates.io reported an upload error")
    print(f"Published to crates.io: {crate.name}", flush=True)


def publish(bundle: Path, identity: dict[str, str]) -> None:
    artifacts = verify_bundle(bundle, identity)
    version = identity["version"]
    crate = bundle / f"baux-{version}.crate"
    metadata = crate_metadata(crate_manifest(crate, version))
    releases = registry_read("https://index.crates.io/ba/ux/baux", missing="")
    crate_entry = next(
        (
            entry
            for entry in map(json.loads, releases.splitlines())
            if entry["vers"] == version
        ),
        None,
    )
    if crate_entry is not None and crate_entry["yanked"]:
        raise ValueError(f"{crate.name} is yanked on crates.io")
    crate_done = already_published(
        crate.name, artifacts[crate.name], crate_entry["cksum"] if crate_entry else None
    )
    pypi = json.loads(
        registry_read(f"https://pypi.org/pypi/baux/{version}/json", missing="{}")
    )
    existing = {
        entry["filename"]: entry["digests"]["sha256"] for entry in pypi.get("urls", [])
    }
    wheels = [
        str(bundle / name)
        for name, checksum in artifacts.items()
        if name.endswith(".whl")
        and not already_published(name, checksum, existing.get(name))
    ]

    print(
        f"Publishing BAUX {version} from JJ revision {identity['revision']}", flush=True
    )
    crate_token = (
        None if crate_done else credential("CARGO_REGISTRY_TOKEN", "crates.io")
    )
    pypi_token = credential("UV_PUBLISH_TOKEN", "PyPI") if wheels else None
    if crate_token:
        upload_crate(crate, metadata, crate_token)
    if pypi_token:
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("UV_PUBLISH_")
        }
        env["UV_PUBLISH_TOKEN"] = pypi_token
        subprocess.run(
            [
                "uv",
                "--no-config",
                "publish",
                "--trusted-publishing",
                "never",
                "--publish-url",
                "https://upload.pypi.org/legacy/",
                *wheels,
            ],
            env=env,
            check=True,
        )


def _acquirelock(lock) -> None:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise ValueError("another BAUX release command is running") from error


def _runrelease(root: Path, *, publish_mode: bool) -> None:
    commit = revision(root)
    version = tomllib.loads(git(root, "show", f"{commit}:pyproject.toml"))["project"][
        "version"
    ]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("expected a stable three-part release version")
    verify_versions(root, commit, version)
    identity = {"version": version, "revision": commit}
    staging = root / "dist" / "release"
    staging.mkdir(parents=True, exist_ok=True)
    bundle = staging / f"baux-{version}-{commit}"
    with (staging / ".lock").open("a") as lock:
        _acquirelock(lock)
        if publish_mode:
            publish(bundle, identity)
        else:
            prepare(root, bundle, identity)
            print(f"Verified release bundle: {bundle}", flush=True)


def _runmain(publish: bool) -> None:
    root = Path.cwd()
    try:
        _runrelease(root, publish_mode=publish)
    except (
        OSError,
        subprocess.CalledProcessError,
        EOFError,
        KeyError,
        ValueError,
        tarfile.TarError,
    ) as error:
        click.echo(f"baux release: {error}", err=True)
        raise SystemExit(1) from None


main: click.Command = click.Command(
    name="main",
    callback=_runmain,
    params=[click.Option(["--publish"], is_flag=True)],
)


if __name__ == "__main__":
    main()
