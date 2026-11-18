"""Canonical qualified digests (OCI/REAPI form ``alg:hex``).

Single representation for content identity across Baux tooling. Bare hex
is never a digest: the algorithm travels with the value. Mirror of the
Rust ``baux_artifact::digest`` module; shared test vectors below must
agree with the Rust unit test.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Digest:
    alg: str
    hex: str
    size: int = 0

    def qualified(self) -> str:
        return f"{self.alg}:{self.hex}"


def _validhex(hextext: str) -> bool:
    return len(hextext) == 64 and all(c in "0123456789abcdef" for c in hextext)


def frombare(alg: str, hextext: str) -> Digest:
    lowered = hextext.lower()
    if alg not in ("blake3", "sha256") or not _validhex(lowered):
        raise ValueError(f"invalid {alg} digest hex")
    return Digest(alg=alg, hex=lowered, size=0)


def parsedigest(text: str) -> Digest:
    alg, sep, hextext = text.partition(":")
    if not sep:
        raise ValueError(f"digest must be qualified alg:hex, got {text}")
    return frombare(alg, hextext)


def sha256digest(data: bytes) -> Digest:
    return Digest(alg="sha256", hex=hashlib.sha256(data).hexdigest(), size=len(data))


def filedigest(path: Path) -> Digest:
    data = path.read_bytes()
    return sha256digest(data)


def treedigest(directory: Path) -> Digest:
    """Canonical tree SHA-256 over length-prefixed names and contents.

    Byte-identical framing to the historical seals_lean tree hash, so
    existing manifest values keep verifying through the canonical type.
    """
    files = sorted(
        p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()
    )
    hasher = hashlib.sha256()
    total = 0
    for rel in files:
        name = rel.encode("utf-8")
        raw = (directory / rel).read_bytes()
        hasher.update(struct.pack("<Q", len(name)))
        hasher.update(name)
        hasher.update(struct.pack("<Q", len(raw)))
        hasher.update(raw)
        total += len(raw)
    return Digest(alg="sha256", hex=hasher.hexdigest(), size=total)


def testvectors() -> dict[str, str]:
    return {
        "sha256_empty": sha256digest(b"").hex,
        "sha256_abc": sha256digest(b"abc").hex,
    }
