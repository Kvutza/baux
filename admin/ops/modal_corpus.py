"""Slowrun GPT-2 (V=50,257) FineWeb 100M BAUXPTN1 corpus materializer."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

CONTEXT = 4096
GPT2_VOCAB = 50_257
SLOWRUN_KEY = "slowrun_gpt2_100m"
MAGIC = b"BAUXPTN1"


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _tokenize(dataset_iter: object, enc: object, budget: int) -> tuple[list[int], int]:
    bos = enc._special_tokens["<|endoftext|>"]  # type: ignore[attr-defined]
    out: list[int] = []
    docs = 0
    for doc in dataset_iter:  # type: ignore[attr-defined]
        toks = [bos, *enc.encode_ordinary(doc["text"])]  # type: ignore[attr-defined]
        take = min(len(toks), budget - len(out))
        out.extend(toks[:take])
        docs += 1
        if len(out) >= budget:
            break
    return out[:budget], docs


def _writeptn(path: Path, tokens: list[int], vocab: int) -> tuple[int, int, str]:
    import numpy as np

    seqs = (len(tokens) // CONTEXT) & ~1
    if seqs < 2:
        raise ValueError(f"need >= 2 sequences of {CONTEXT} tokens, got {len(tokens)}")
    count = seqs * CONTEXT
    arr = np.asarray(tokens[:count], dtype="<u2")
    header = MAGIC + struct.pack("<IIII", vocab, CONTEXT, seqs, 0)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        fh.write(header)
        fh.write(arr.tobytes())
    tmp.replace(path)
    return seqs, count, _sha256(path)


def _exactbpt(enc: object, tokens: list[int]) -> float:
    bos = enc._special_tokens["<|endoftext|>"]  # type: ignore[attr-defined]
    lengths = [
        0 if i == bos else len(enc.decode_single_token_bytes(i))  # type: ignore[attr-defined]
        for i in range(GPT2_VOCAB)
    ]
    total_bytes = sum(lengths[t] for t in tokens)
    total_non_bos = sum(1 for t in tokens if t != bos)
    return total_bytes / max(total_non_bos, 1)


def _packsplit(
    path: Path, tokens: list[int], docs: int | None = None
) -> dict[str, object]:
    seqs, count, sha = _writeptn(path, tokens, GPT2_VOCAB)
    entry: dict[str, object] = {"sequences": seqs, "tokens": count, "sha256": sha}
    if docs is not None:
        entry["documents"] = docs
    return entry


def pack_slowrun(
    out_dir: Path,
    train_tokens: int = 100_000_000,
    val_tokens: int = 10_000_000,
) -> dict[str, object]:
    """Stream FineWeb sample-10BT using qlabs-eng/slowrun's exact GPT-2 order."""
    import tiktoken
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    it = iter(
        load_dataset(
            "HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True
        )
    )
    val_toks, val_docs = _tokenize(it, enc, val_tokens)
    tr_toks, tr_docs = _tokenize(it, enc, train_tokens)
    del it

    manifest: dict[str, object] = {
        "format": "baux.pretraining.v2",
        "recipe_id": SLOWRUN_KEY,
        "recipe": {
            "preset": "slowrun_gpt2_100m_v1",
            "context": CONTEXT,
            "tokenizer": {"kind": "gpt2_bpe", "vocabulary": GPT2_VOCAB},
            "bytes_per_token": _exactbpt(enc, val_toks),
        },
        "splits": {
            "train": _packsplit(out_dir / "train.bauxptn", tr_toks, tr_docs),
            "validation": _packsplit(
                out_dir / "validation.bauxptn", val_toks, val_docs
            ),
            "test": _packsplit(out_dir / "test.bauxptn", val_toks[-CONTEXT * 258 :]),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
