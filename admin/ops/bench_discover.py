"""Dual-Gate Lean 4 + Unified-IR Silicon Discovery Harness for BAUX.

Combines:
1. Gate 1 (Formal): Immutable SHA-256 sealed `BauxResearch/Bench/Setups/*.lean`
   + Lean 4 kernel meta-auditor (`lake exe bench-audit`) enforcing standard
   axioms `{propext, Classical.choice, Quot.sound}` and exact `UpperBound` /
   `LowerBound` / `TightBound` signatures.
2. Gate 2 (Silicon): Links formal benchmark families to `TensorIr.lean` /
   `baux::semantics::ir` kernels and locked 3-seed NVIDIA H100
   `slowrun_gpt2_100m` (`T>=32768 bf16`) baselines so automated Researcher vs.
   Reviewer loops optimize both formal complexity and real GPU Pareto frontiers.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import click

ROOT = Path(__file__).resolve().parents[2]
LEAN_DIR = ROOT / "research/lean"
BENCH_DIR = LEAN_DIR / "BauxResearch/Bench"
SEAL_FILE = ROOT / "research/extraction/bench_seals.toml"
LEDGER_FILE = ROOT / ".cache/baux/runs/bench_frontier.json"

SILICON_FRONTIER: dict[str, dict[str, str]] = {
    "ZeroTrans": {
        "ir": "baux::semantics::bayes_op::lower_ir::{emit_kacz, lower_train}",
        "h100": "polar 76,879 tok/s (val4 8.6821, ctx +0.2773, 0B spills)",
    },
    "MatrixSpec": {
        "ir": "baux::semantics::bayes_op::lower_ir::{emit_polar, emit_mnd}",
        "h100": "mnd-polar 73,619 tok/s (val4 8.7039, ctx +0.3481, 0B spills)",
    },
    "KronAffine": {
        "ir": "baux::semantics::bayes_op::lower_ir::emit_kron",
        "h100": "kron-polar 57,146 tok/s (val4 9.0741, ctx +0.3776, 0B spills)",
    },
    "NoDimSurf": {
        "ir": "baux::semantics::ir::krig::lower_krig + surrogate::signed_coreset",
        "h100": "state/krig Q=256 GPU 0.597ms vs CPU 1.96ms (0B spills)",
    },
    "KernelZo": {
        "ir": "baux::semantics::optimizer::{seed_basis, krig}",
        "h100": "1-query gradient-free kernel ZO estimator (CPU/Metal/CUDA)",
    },
    "ManifoldTr": {
        "ir": "baux::semantics::neighbor + trust_region + eval_manifolds.py",
        "h100": "Poincare/Fisher-Rao/Stiefel variable-metric trust region",
    },
    "OnlineEm": {
        "ir": "baux::semantics::bayes_op::lower_mhc::lower_mhc",
        "h100": "mhc_metal PASS (gumbel 5.5561->5.0717, mhc 5.5082->4.9693)",
    },
    "WakeReadout": {
        "ir": "baux::semantics::bayes_op::lower_mhc::lower_readout",
        "h100": "GumbelSoftmax K=8 shortlist readout (0 [T,V] scratch allocs)",
    },
    "GuardCtrl": {
        "ir": "baux::semantics::bayes_op::lower_ir::ctrl_guard",
        "h100": "state/guard exact_skip=true eval_pure=true bk=[0,0,0]",
    },
    "BidiagGap": {
        "ir": "baux::semantics::bayes_op::lower_ir::{mnd_diag, emit_kacz}",
        "h100": "TARGET: beat Muon 10M (val4 5.4683, 1.7766 bpb, 64.07 ms/step)",
    },
    "HyperRate": {
        "ir": "baux::semantics::bayes_op::lower_ir::{emit_polar, mona_ssa}",
        "h100": "TARGET: beat Muon 10M eps^-2 rate via eps^-7/4 + Polar (55.6 ms)",
    },
    "KaczDrift": {
        "ir": "baux::semantics::bayes_op::lower_ir::emit_kacz (0-W^T)",
        "h100": "TARGET: close 12-layer 0-W^T Kaczmarz drift vs BP+Muon 5.4683",
    },
    "MoreauProx": {
        "ir": "baux::semantics::bayes_op::lower_ir::lower_prox (0-STE)",
        "h100": "0-STE Moreau proximal complexity O(Delta0 / (gamma * eps^2))",
    },
    "SurrogateBo": {
        "ir": "baux::semantics::ir::krig + trust_region + evals/*",
        "h100": "BPANN/RKHS cone + trustRange + spatial suboptimality regret",
    },
    "MetricGs": {
        "ir": "baux::semantics::bayes_op::lower_ir::{gs_mdot, gs_edot, gs_proj}",
        "h100": "M-geodesic tangent projection: O(1) in kappa_diag + Omega(sqrt(T))",
    },
    "KaczVel": {
        "ir": "baux::semantics::bayes_op::lower_ir::{kacz_pred, kacz_vupd}",
        "h100": "2nd-order 0-W^T Kaczmarz: O(H eta^2/gamma^2), kappa < 2g/(2-g)",
    },
    "NewtonMuon": {
        "ir": "baux::semantics::bayes_op::lower_ir::{spike_apply, emit_polar}",
        "h100": "O(k n^2) Woodbury Newton-Muon: kappa-free under 0-W^T bias alpha",
    },
    "TiedAlias": {
        "ir": "baux::semantics::bayes_op::lower_ir::embed (0 second-moment LMO)",
        "h100": "AF-Muon alias-pullback LMO: d-free & kappa_zipf-free tied embed",
    },
    "AdaNs": {
        "ir": "baux::semantics::bayes_op::lower_ir::emit_polar (adaptive NS)",
        "h100": "Fitting-free adaptive scale + 0-W^T bias smoothed GBPA regret",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reseal() -> int:
    """Recompute SHA-256 seals for Template.lean, Audit.lean, and Setups/*.lean."""
    files: list[Path] = []
    for core in ("Template.lean", "Audit.lean"):
        p = BENCH_DIR / core
        if p.is_file():
            files.append(p)
    files.extend(sorted((BENCH_DIR / "Setups").glob("*.lean")))
    lines = [
        "# Cryptographic SHA-256 seals for immutable BAUX Lean 4 benchmark setups.",
        "# Regenerate only when intentionally adding or updating a Setup:",
        "#   python3 admin/ops/bench_discover.py reseal",
        "",
        "[seals]",
    ]
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        lines.append(f'"{rel}" = "{_sha256(path)}"')
    lines.append("")
    SEAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    SEAL_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"reseal: wrote {len(files)} setup seal(s) to {SEAL_FILE.relative_to(ROOT)}")
    return 0


def audit() -> int:
    """Run Gate 1 (`lake build`, `bench-audit`, seals) and print frontier ledger."""
    LEDGER_FILE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["lake", "build", "BauxResearch.Bench", "bench-audit"],
        cwd=LEAN_DIR,
        check=True,
    )
    subprocess.run(
        ["lake", "exe", "bench-audit", "--json", str(LEDGER_FILE)],
        cwd=LEAN_DIR,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "admin/tools/verify_seals.py"),
            "--root",
            str(ROOT),
        ],
        cwd=ROOT,
        check=True,
    )
    recs = json.loads(LEDGER_FILE.read_text(encoding="utf-8"))
    print(f"\n=== BAUX Dual-Gate Frontier Ledger ({len(recs)} verified bounds) ===")
    for r in recs:
        stem = r["module"].rsplit(".", 1)[-1]
        sil = SILICON_FRONTIER.get(stem, {})
        setup_short = r["setup"].rsplit(".", 1)[-1]
        print(
            f"[{r['kind']:5s}] {r['theorem']:48s} | setup={setup_short}"
            f" | silicon={sil.get('h100', 'unmapped')}"
        )
    return 0


def emit_prompt(stem: str) -> int:
    """Emit Researcher + Hostile Reviewer dual-gate prompt for a sealed Setup."""
    setup_path = BENCH_DIR / "Setups" / f"{stem}.lean"
    thm_path = BENCH_DIR / "Theorems" / f"{stem}.lean"
    if not setup_path.is_file():
        avail = sorted(p.stem for p in (BENCH_DIR / "Setups").glob("*.lean"))
        raise SystemExit(f"unknown setup {stem!r}; available: {', '.join(avail)}")
    sil = SILICON_FRONTIER.get(stem, {"ir": "baux::semantics::ir", "h100": "N/A"})
    setup_src = setup_path.read_text(encoding="utf-8").strip()
    thm_src = thm_path.read_text(encoding="utf-8").strip() if thm_path.is_file() else ""
    parts = [
        f"# BAUX Dual-Gate Optimization Discovery Brief: `{stem}`\n",
        "## Immutable Sealed Setup (SHA-256 sealed in bench_seals.toml)",
        f"File: `{setup_path.relative_to(ROOT)}`",
        f"```lean\n{setup_src}\n```\n",
        f"## Current Verified Frontier (`{thm_path.relative_to(ROOT)}`)",
        f"```lean\n{thm_src or '-- none yet'}\n```\n",
        "## Silicon Dual-Gate Contract",
        f"- Unified IR Target: `{sil['ir']}`",
        f"- Locked H100 Baseline: `{sil['h100']}`",
        "- Gate 1 (Formal): Beat or tighten `budget`/`floor` under the exact sealed",
        "  Setup. Pass `lake build BauxResearch.Bench` + `lake exe bench-audit` with",
        "  zero `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`",
        "  only, zero warnings, and `./baux names` compliance.",
        "- Gate 2 (Silicon): Lower cleanly into `baux::semantics::ir` (`0 B` spills",
        "  via `tile-audit`, `77/77` `tile-parity`) and advance the locked 3-seed",
        "  H100 `slowrun_gpt2_100m` Pareto frontier `(val4, ctx_gain, tok/s)`.\n",
        "## Hostile Reviewer Checklist",
        f"1. `Setups/{stem}.lean` byte-identical (`verify_seals.py`)?",
        "2. `make` depends strictly on `S.Public` (no peeking at hidden state)?",
        "3. Strictly stronger `budget`/`floor` in an explicit non-degenerate regime?",
        "4. If promoted to silicon, does 3-seed H100 strictly improve or dominate?",
    ]
    print("\n".join(parts))
    return 0


@click.group(name="bench-discover")
def cli() -> None:
    """BAUX Dual-Gate Lean + Silicon Discovery CLI."""


@cli.command(name="reseal")
def resealcmd() -> None:
    """Seal Bench/Template, Audit, and Setups/*.lean."""
    reseal()


@cli.command(name="audit")
def auditcmd() -> None:
    """Run bench-audit + seal check + frontier ledger."""
    audit()


def promptcmd(setup: str) -> None:
    """Emit Researcher/Reviewer prompt for SETUP."""
    emit_prompt(setup)


cli.add_command(
    click.Command(
        name="prompt",
        callback=promptcmd,
        help=promptcmd.__doc__,
        params=[click.Argument(["setup"])],
    )
)


def main(argv: list[str] | None = None) -> int:
    try:
        cli.main(args=list(argv) if argv is not None else None, standalone_mode=False)
    except click.exceptions.Exit as exc:
        return int(exc.exit_code or 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
