"""CPU-side PTX spill and floating-point atomic gate for `baux-cuda`."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
_FP_ATOMIC_RE = re.compile(r"\b(?:atom|red)\b[^\n;]*\.add\.(?:f16|bf16|f32|f64)\b")
_FUNC_RE = re.compile(r"Compiling entry function '([^']+)'")
_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers(?:,\s+(\d+)\s+bytes\s+smem)?")
_BOEP_HINTS = (
    "gemm_nn_f16",
    "gemm_nt_bf16",
    "gemm_nt128",
    "nt_splitk",
    "nt_splitk128",
    "nt_half",
    "nt_wide",
    "nt_skh",
    "nt_skw",
    "gemm_tn_f16",
    "gemm_tn_bf16",
    "gemm_tn128",
    "tn_wide",
    "tn_splitk",
    "cross_hf",
    "cross_splitk",
    "reduce_splitk",
    "boep_init_master",
    "boep_pg_prec_tile",
    "boep_pg_csr_prec",
    "boep_fn_prec",
    "boep_prec_ema",
    "boep_polya_apply",
    "boep_col_sq",
    "boep_routed_sq_h16",
    "boep_routed_sq_f32",
    "boep_diag_inv",
    "boep_gram_ema",
    "boep_msg_ema",
    "boep_msg_nest",
    "boep_diag_rows",
    "boep_kron_left",
    "boep_kron_rms",
    "boep_kron_apply",
    "ro_logits_lse",
    "ro_logits128",
    "exact_lse",
    "ro_exp_bf16",
    "ro_exp_half",
    "ro_exp_pg_bf16",
    "ro_exp_pg_half",
    "proj_perp",
    "proj_emb",
    "boep_ro_gumbel_sample",
    "boep_ro_gumbel_delta",
    "lbl_accum",
    "tok_gather",
    "gather_emb",
    "in_accum",
    "fn_grad",
    "bgemm_nn",
    "bgemm_nt",
    "bgemm_tn",
    "spd_rows",
    "spd_reduce",
    "spd_apply",
    "boep_axpby_f32",
    "cgls_norm",
    "cgls_normf",
    "cgls_res",
    "cgls_step",
    "cgls_dir",
    "cgls_upd",
    "rcgls_norm",
    "rcgls_normf",
    "rcgls_res",
    "rcgls_step",
    "rcgls_fwd",
    "rcgls_grad",
    "rcgls_pull",
    "boep_cell",
    "boep_rcell",
    "boep_em_q",
    "boep_em_kv_part",
    "boep_em_kv_reduce",
    "em_router_tgt",
    "boep_rxz",
    "boep_rxz_ema",
    "boep_rb_solve",
    "boep_rdown_grad",
    "boep_rpull_dir",
    "boep_rgu_fwd",
    "boep_rgu_grad",
    "cast_f32_to_f16",
    "cast_f32_to_bf16",
    "cast_f16_to_f32",
    "cast_f16_to_bf16",
    "cast_kv16",
    "sync_readout",
    "pack_route",
    "zero_u32",
    "zero_f32",
    "boep_stream_rms",
    "boep_rms_pull",
    "boep_mhc_init",
    "boep_mhc_branch",
    "boep_mhc_step",
    "boep_mhc_sum4",
    "boep_unrope_qkv",
    "boep_add_f32",
    "boep_rscatter_add",
    "pisa_select",
    "pisa_multihead",
    "mhc_predict",
    "mhc_mix",
)


def _stubenv(env: dict[str, str]) -> dict[str, str]:
    """Provide libcuda.so.1 stub so `baux-cuda boep-ptx` runs on CPU-only builders."""
    stub_dir = Path(tempfile.gettempdir()) / "cuda-stubs"
    stub_dir.mkdir(exist_ok=True)
    link = stub_dir / "libcuda.so.1"
    src = Path("/usr/local/cuda/lib64/stubs/libcuda.so")
    if src.exists() and not link.exists():
        link.symlink_to(src)
    out = dict(env)
    prev = out.get("LD_LIBRARY_PATH", "")
    out["LD_LIBRARY_PATH"] = f"{stub_dir}:{prev}" if prev else str(stub_dir)
    return out


def _extractptx(binary: Path, ptx_dir: Path, env: dict[str, str]) -> list[Path]:
    if ptx_dir.exists():
        shutil.rmtree(ptx_dir)
    subprocess.run(
        [str(binary), "boep-ptx", str(ptx_dir)],
        env=_stubenv(env),
        check=True,
    )
    for ir in sorted(ptx_dir.glob("*.ll")):
        subprocess.run(
            [
                "/usr/bin/llc-21",
                "-march=nvptx64",
                "-mcpu=sm_80",
                "-O3",
                str(ir),
                "-o",
                str(ir.with_suffix(".ptx")),
            ],
            env=env,
            check=True,
        )
    ptx_files = sorted(ptx_dir.glob("*.ptx"))
    if not ptx_files:
        raise RuntimeError(f"No .ptx files extracted to {ptx_dir}")
    boep_ptx = [p for p in ptx_files if "boep" in p.read_text(errors="ignore")]
    return boep_ptx or ptx_files


def _scanptxas(
    ptx: Path,
    env: dict[str, str],
    stats: dict[str, dict[str, int]],
    spills: list[str],
) -> None:
    proc = subprocess.run(
        ["ptxas", "-arch=sm_80", "-O3", "--verbose", str(ptx), "-o", "/dev/null"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    cur_fn: str | None = None
    for line in proc.stdout.splitlines():
        if m_fn := _FUNC_RE.search(line):
            cur_fn = m_fn.group(1)
            stats.setdefault(
                cur_fn, {"regs": 0, "smem": 0, "stack": 0, "stores": 0, "loads": 0}
            )
            continue
        if cur_fn is None:
            continue
        _recordptx(cur_fn, line, stats[cur_fn], spills)


def _recordptx(
    cur_fn: str, line: str, entry: dict[str, int], spills: list[str]
) -> None:
    if m_sp := _SPILL_RE.search(line):
        st, sto, ld = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
        entry.update({"stack": st, "stores": sto, "loads": ld})
        if (st or sto or ld) and any(h in cur_fn for h in _BOEP_HINTS):
            spills.append(
                f"{cur_fn}: stack={st}B spill_stores={sto}B spill_loads={ld}B"
            )
    if m_rg := _REGS_RE.search(line):
        entry["regs"] = int(m_rg.group(1))
        entry["smem"] = int(m_rg.group(2)) if m_rg.group(2) else entry["smem"]


def audit_ptx(binary: Path, env: dict[str, str]) -> str:
    """Verify 0 B stack/spills and 0 FP atomics across all BO-EP kernels on CPU."""
    boep_ptx = _extractptx(binary, Path(tempfile.gettempdir()) / "boep-ptx", env)
    stats: dict[str, dict[str, int]] = {}
    spills: list[str] = []
    fp_atomics = sum(
        1
        for ptx in boep_ptx
        for raw in ptx.read_text(errors="ignore").splitlines()
        if _FP_ATOMIC_RE.search(raw.split("//", 1)[0])
    )
    for ptx in boep_ptx:
        _scanptxas(ptx, env, stats, spills)
    found = {k: v for k, v in sorted(stats.items()) if any(h in k for h in _BOEP_HINTS)}
    if len(found) < 25:
        raise RuntimeError(
            f"Expected >= 25 BO-EP kernels in PTX audit, found {len(found)}"
        )
    if spills:
        raise RuntimeError("PTX register spills detected:\n" + "\n".join(spills))
    if fp_atomics:
        raise RuntimeError(f"Floating-point PTX atomics detected ({fp_atomics} ops)")
    summary = (
        f"ptxas audit: {len(found)} BO-EP kernels, 0 B stack/spills, 0 FP atomics "
        f"(max_regs={max(v['regs'] for v in found.values())})\n"
    )
    print(summary, end="", flush=True)
    return summary
