//! Raw `nvptx64` inline PTX ISA lowering via `core::arch::asm!`.
//!
//! Used when targeting `nvptx64` directly without the `cuda-oxide` host-MIR
//! codegen backend. Every instruction targets `sm_80+` (PTX ISA 7.0+ / 8.x /
//! 9.x).

use core::arch::asm;

#[inline(always)]
pub(super) unsafe fn shared_addr(ptr: *const u8) -> u32 {
    let addr: u32;
    asm!(
        "cvta.to.shared.u32 {dst}, {src};",
        dst = out(reg32) addr,
        src = in(reg64) ptr,
        options(pure, nomem, nostack, preserves_flags),
    );
    addr
}

#[inline(always)]
pub(super) unsafe fn cp_async_cg_16(smem_addr: u32, gmem_ptr: *const u8) {
    asm!(
        "{{ .reg .u64 g; cvta.to.global.u64 g, {src}; cp.async.cg.shared.global [{dst}], [g], 16; }}",
        dst = in(reg32) smem_addr,
        src = in(reg64) gmem_ptr,
        options(nostack, preserves_flags),
    );
}

#[inline(always)]
pub(super) unsafe fn cp_async_commit() {
    asm!("cp.async.commit_group;", options(nostack, preserves_flags),);
}

#[inline(always)]
pub(super) unsafe fn cp_async_wait_all() {
    asm!("cp.async.wait_all;", options(nostack, preserves_flags),);
}

#[inline(always)]
pub(super) unsafe fn cp_async_wait_group<const N: u32>() {
    asm!(
        "cp.async.wait_group {n};",
        n = const N,
        options(nostack, preserves_flags),
    );
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x4(smem_addr: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    asm!(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{addr}];",
        r0 = out(reg32) r0,
        r1 = out(reg32) r1,
        r2 = out(reg32) r2,
        r3 = out(reg32) r3,
        addr = in(reg32) smem_addr,
        options(nostack, preserves_flags),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x4_trans(smem_addr: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    asm!(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{addr}];",
        r0 = out(reg32) r0,
        r1 = out(reg32) r1,
        r2 = out(reg32) r2,
        r3 = out(reg32) r3,
        addr = in(reg32) smem_addr,
        options(nostack, preserves_flags),
    );
    [r0, r1, r2, r3]
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x2(smem_addr: u32) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    asm!(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{r0}, {r1}}}, [{addr}];",
        r0 = out(reg32) r0,
        r1 = out(reg32) r1,
        addr = in(reg32) smem_addr,
        options(nostack, preserves_flags),
    );
    [r0, r1]
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x2_trans(smem_addr: u32) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    asm!(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{{r0}, {r1}}}, [{addr}];",
        r0 = out(reg32) r0,
        r1 = out(reg32) r1,
        addr = in(reg32) smem_addr,
        options(nostack, preserves_flags),
    );
    [r0, r1]
}

#[inline(always)]
pub(super) fn match_any(value: u32) -> u32 {
    let mask: u32;
    let lanes = 0xffff_ffff_u32;
    unsafe {
        asm!(
            "match.any.sync.b32 {dst}, {src}, {lanes};",
            dst = out(reg32) mask,
            src = in(reg32) value,
            lanes = in(reg32) lanes,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    mask
}

#[inline(always)]
pub(super) fn cvt_tf32(value: f32) -> u32 {
    let out: u32;
    unsafe {
        asm!(
            "cvt.rna.tf32.f32 {dst}, {src};",
            dst = out(reg32) out,
            src = in(reg32) value,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[inline(always)]
pub(super) fn exp_approx(value: f32) -> f32 {
    let out: f32;
    let scaled = value * core::f32::consts::LOG2_E;
    unsafe {
        asm!(
            "ex2.approx.ftz.f32 {dst}, {src};",
            dst = out(reg32) out,
            src = in(reg32) scaled,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[inline(always)]
pub(super) unsafe fn mma_f16(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \
         {{{d0}, {d1}, {d2}, {d3}}}, \
         {{{a0}, {a1}, {a2}, {a3}}}, \
         {{{b0}, {b1}}}, \
         {{{c0}, {c1}, {c2}, {c3}}};",
        d0 = out(reg32) d0,
        d1 = out(reg32) d1,
        d2 = out(reg32) d2,
        d3 = out(reg32) d3,
        a0 = in(reg32) a[0],
        a1 = in(reg32) a[1],
        a2 = in(reg32) a[2],
        a3 = in(reg32) a[3],
        b0 = in(reg32) b[0],
        b1 = in(reg32) b[1],
        c0 = in(reg32) c[0],
        c1 = in(reg32) c[1],
        c2 = in(reg32) c[2],
        c3 = in(reg32) c[3],
        options(nomem, nostack, preserves_flags),
    );
    [d0, d1, d2, d3]
}

#[inline(always)]
pub(super) unsafe fn atomic_add_u32(ptr: *mut u32, val: u32) -> u32 {
    let old: u32;
    asm!(
        "{{ .reg .u64 g; cvta.to.global.u64 g, {addr}; atom.global.add.u32 {old}, [g], {val}; }}",
        old = out(reg32) old,
        addr = in(reg64) ptr,
        val = in(reg32) val,
        options(nostack, preserves_flags),
    );
    old
}

#[inline(always)]
pub(super) unsafe fn sync_warp() {
    asm!(
        "bar.warp.sync 0xffffffff;",
        options(nostack, preserves_flags),
    );
}

#[inline(always)]
pub(super) unsafe fn mma_bf16(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \
         {{{d0}, {d1}, {d2}, {d3}}}, \
         {{{a0}, {a1}, {a2}, {a3}}}, \
         {{{b0}, {b1}}}, \
         {{{c0}, {c1}, {c2}, {c3}}};",
        d0 = out(reg32) d0,
        d1 = out(reg32) d1,
        d2 = out(reg32) d2,
        d3 = out(reg32) d3,
        a0 = in(reg32) a[0],
        a1 = in(reg32) a[1],
        a2 = in(reg32) a[2],
        a3 = in(reg32) a[3],
        b0 = in(reg32) b[0],
        b1 = in(reg32) b[1],
        c0 = in(reg32) c[0],
        c1 = in(reg32) c[1],
        c2 = in(reg32) c[2],
        c3 = in(reg32) c[3],
        options(nomem, nostack, preserves_flags),
    );
    [d0, d1, d2, d3]
}

#[inline(always)]
pub(super) unsafe fn mma_tf32(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    asm!(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 \
         {{{d0}, {d1}, {d2}, {d3}}}, \
         {{{a0}, {a1}, {a2}, {a3}}}, \
         {{{b0}, {b1}}}, \
         {{{c0}, {c1}, {c2}, {c3}}};",
        d0 = out(reg32) d0,
        d1 = out(reg32) d1,
        d2 = out(reg32) d2,
        d3 = out(reg32) d3,
        a0 = in(reg32) a[0],
        a1 = in(reg32) a[1],
        a2 = in(reg32) a[2],
        a3 = in(reg32) a[3],
        b0 = in(reg32) b[0],
        b1 = in(reg32) b[1],
        c0 = in(reg32) c[0],
        c1 = in(reg32) c[1],
        c2 = in(reg32) c[2],
        c3 = in(reg32) c[3],
        options(nomem, nostack, preserves_flags),
    );
    [d0, d1, d2, d3]
}
