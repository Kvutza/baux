//! `cuda-oxide` inline PTX ISA lowering via `cuda_device::ptx_asm!`.
//!
//! `cuda-oxide` compiles device crates on the host triple (`x86_64`) and
//! translates `ptx_asm!` / `shared::cvta_generic_to_shared_u32` directly to
//! LLVM NVVM IR and `sm_80+` PTX (rejecting host `core::arch::asm!`).

use cuda_device::{ptx_asm, shared};

#[inline(always)]
pub(super) unsafe fn shared_addr(ptr: *const u8) -> u32 {
    shared::cvta_generic_to_shared_u32(ptr)
}

#[inline(always)]
pub(super) unsafe fn cp_async_cg_16(smem_addr: u32, gmem_ptr: *const u8) {
    ptx_asm!(
        "{ .reg .u64 g; cvta.to.global.u64 g, %1; cp.async.cg.shared.global [%0], [g], 16; }",
        in("r") smem_addr,
        in("l") gmem_ptr as u64,
        clobber("memory"),
    );
}

#[inline(always)]
pub(super) unsafe fn cp_async_commit() {
    ptx_asm!("cp.async.commit_group;", clobber("memory"));
}

#[inline(always)]
pub(super) unsafe fn cp_async_wait_all() {
    ptx_asm!("cp.async.wait_all;", clobber("memory"));
}

#[inline(always)]
pub(super) unsafe fn cp_async_wait_group<const N: u32>() {
    ptx_asm!("cp.async.wait_group %0;", in("n") N, clobber("memory"));
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x4(smem_addr: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];",
        out("=r") r0,
        out("=r") r1,
        out("=r") r2,
        out("=r") r3,
        in("r") smem_addr,
        clobber("memory"),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x4_trans(smem_addr: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];",
        out("=r") r0,
        out("=r") r1,
        out("=r") r2,
        out("=r") r3,
        in("r") smem_addr,
        clobber("memory"),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x2(smem_addr: u32) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];",
        out("=r") r0,
        out("=r") r1,
        in("r") smem_addr,
        clobber("memory"),
    );
    [r0, r1]
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x2_trans(smem_addr: u32) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    ptx_asm!(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];",
        out("=r") r0,
        out("=r") r1,
        in("r") smem_addr,
        clobber("memory"),
    );
    [r0, r1]
}

#[inline(always)]
pub(super) fn match_any(value: u32) -> u32 {
    let mask: u32;
    let lanes = 0xffff_ffff_u32;
    unsafe {
        ptx_asm!(
            "match.any.sync.b32 %0, %1, %2;",
            out("=r") mask,
            in("r") value,
            in("r") lanes,
            options(register_only),
        );
    }
    mask
}

#[inline(always)]
pub(super) fn cvt_tf32(value: f32) -> u32 {
    let out: u32;
    unsafe {
        ptx_asm!(
            "cvt.rna.tf32.f32 %0, %1;",
            out("=r") out,
            in("f") value,
            options(register_only, may_diverge),
        );
    }
    out
}

#[inline(always)]
pub(super) fn exp_approx(value: f32) -> f32 {
    let out: f32;
    let scaled = value * core::f32::consts::LOG2_E;
    unsafe {
        ptx_asm!(
            "ex2.approx.ftz.f32 %0, %1;",
            out("=f") out,
            in("f") scaled,
            options(register_only, may_diverge),
        );
    }
    out
}

#[inline(always)]
pub(super) unsafe fn mma_f16(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    ptx_asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};",
        out("=f") d0,
        out("=f") d1,
        out("=f") d2,
        out("=f") d3,
        in("r") a[0],
        in("r") a[1],
        in("r") a[2],
        in("r") a[3],
        in("r") b[0],
        in("r") b[1],
        in("f") c[0],
        in("f") c[1],
        in("f") c[2],
        in("f") c[3],
        options(register_only),
    );
    [d0, d1, d2, d3]
}

#[inline(always)]
pub(super) unsafe fn atomic_add_u32(ptr: *mut u32, val: u32) -> u32 {
    let old: u32;
    ptx_asm!(
        "{ .reg .u64 g; cvta.to.global.u64 g, %1; atom.global.add.u32 %0, [g], %2; }",
        out("=r") old,
        in("l") ptr as u64,
        in("r") val,
        clobber("memory"),
    );
    old
}

#[inline(always)]
pub(super) unsafe fn sync_warp() {
    ptx_asm!("bar.warp.sync 0xffffffff;", clobber("memory"));
}

#[inline(always)]
pub(super) unsafe fn mma_bf16(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    ptx_asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};",
        out("=f") d0,
        out("=f") d1,
        out("=f") d2,
        out("=f") d3,
        in("r") a[0],
        in("r") a[1],
        in("r") a[2],
        in("r") a[3],
        in("r") b[0],
        in("r") b[1],
        in("f") c[0],
        in("f") c[1],
        in("f") c[2],
        in("f") c[3],
        options(register_only),
    );
    [d0, d1, d2, d3]
}

#[inline(always)]
pub(super) unsafe fn mma_tf32(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    ptx_asm!(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};",
        out("=f") d0,
        out("=f") d1,
        out("=f") d2,
        out("=f") d3,
        in("r") a[0],
        in("r") a[1],
        in("r") a[2],
        in("r") a[3],
        in("r") b[0],
        in("r") b[1],
        in("f") c[0],
        in("f") c[1],
        in("f") c[2],
        in("f") c[3],
        options(register_only),
    );
    [d0, d1, d2, d3]
}
