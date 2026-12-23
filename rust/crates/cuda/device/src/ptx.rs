//! Linear-modal / FBIP PTX ISA capability surface (`#![no_std]` compatible).
//!
//! All raw inline PTX instructions are isolated behind move-only linear types
//! so hardware pipeline ordering and register-fragment ownership are enforced
//! at compile time with zero runtime overhead (`size_of::<InFlight>() == 0`,
//! `MmaTile` promoted to 4 SSA `.f32` registers).
//!
//! # PTX ISA 8.x / 9.x Architecture Tiers
//!
//! ## Ampere Baseline (`sm_80`, PTX ISA 7.0+ / 8.x / 9.x) — Implemented Here
//! - **Async Global-to-Shared Copy** (PTX ISA §9.7.8.24 `cp.async`):
//!   - `cp.async.cg.shared.global [dst], [src], 16` (§9.7.8.24.2, L1-bypassing
//!     16-byte global-to-shared copy).
//!   - `cp.async.commit_group` (§9.7.8.24.4) mints a linear [`InFlight`] token.
//!   - `cp.async.wait_group N` / `cp.async.wait_all` (§9.7.8.24.5) linearly
//!     consume [`InFlight`] before shared memory is read.
//! - **Warp-Cooperative Matrix Load** (PTX ISA §9.7.16.4.4 `ldmatrix`,
//!   `sm_75+`):
//!   - `ldmatrix.sync.aligned.m8n8.x4.shared.b16` and `.x2` / `.x2.trans`.
//! - **Tensor Core Warp MMA** (PTX ISA §9.7.16.5.14 `mma.sync`, `sm_80+`):
//!   - `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
//!     (`MmaTile::mma_f16`).
//!   - `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`
//!     (`MmaTile::mma_tf32`) paired with `cvt.rna.tf32.f32` (PTX ISA §9.7.9).
//!
//! ## Hopper Extension Point (`sm_90a`, PTX ISA 8.0+ / 9.x)
//! - **TMA Bulk Tensor Copy** (PTX ISA §9.7.8.24.6 `cp.async.bulk.tensor` +
//!   §9.7.12.15 `mbarrier.arrive.expect_tx` / `mbarrier.try_wait.parity`):
//!   plugs into the same linear [`InFlight`] capability pattern by
//!   parameterizing the token over a shared `mbarrier` phase parity instead of
//!   `cp.async.wait_group`.
//! - **Warpgroup Async MMA** (PTX ISA §9.7.16.6 `wgmma.mma_async.sync.aligned`,
//!   `wgmma.fence.sync.aligned`, `wgmma.commit_group`, `wgmma.wait_group`):
//!   generalizes [`MmaTile`] from a 4-register warp fragment (`[f32; 4]`) to a
//!   32-register warpgroup accumulator (`[[f32; 8]; 4]`) coupled to an async
//!   [`InFlight`] group token so registers cannot be read until drained.
//!
//! ## Blackwell Extension Point (`sm_100a`, PTX ISA 8.6+ / 9.x)
//! - **Fifth-Generation Tensor Core & TMEM** (`tcgen05.alloc`, `tcgen05.mma`,
//!   `tcgen05.ld`, `tcgen05.st`, `tcgen05.commit`, `tcgen05.dealloc`): plugs
//!   into the same linear capability discipline by making the TMEM allocation
//!   handle move-only (`!Copy`, linearly consumed by `dealloc`) and returning
//!   an [`InFlight`]-style mbarrier completion token from async `tcgen05.mma`
//!   before `tcgen05.ld` moves accumulator columns back into [`MmaTile`]
//!   registers.

#[cfg(target_arch = "nvptx64")]
#[path = "ptx/nvptx.rs"]
mod isa;

#[cfg(all(not(target_arch = "nvptx64"), feature = "cuda-device", not(test)))]
#[path = "ptx/oxide.rs"]
mod isa;

#[cfg(all(not(target_arch = "nvptx64"), any(not(feature = "cuda-device"), test)))]
#[path = "ptx/host.rs"]
mod isa;

/// Move-only linear capability token representing one committed `cp.async`
/// group.
///
/// Created exclusively by [`cp_async_commit`] and linearly consumed by
/// [`InFlight::wait_all`] or [`InFlight::wait_group`]. Because `InFlight` is
/// `!Copy`, `!Clone`, and `#[must_use]`, a committed async copy group cannot be
/// duplicated or silently forgotten without compiler warnings.
#[must_use = "InFlight async copy group must be linearly waited before reading shared memory"]
pub struct InFlight {
    _private: (),
}

impl InFlight {
    /// Linearly consume this token and wait for all pending `cp.async` groups
    /// issued by the calling thread (`cp.async.wait_all`, PTX ISA §9.7.8.24.5).
    ///
    /// # Safety
    /// Callers must still synchronize threads (`sync_threads`) before reading
    /// shared memory locations written by other threads in the CTA.
    #[inline(always)]
    pub unsafe fn wait_all(self) {
        let _ = self;
        isa::cp_async_wait_all();
    }

    /// Linearly consume this token and wait until at most `N` recent committed
    /// `cp.async` groups remain in flight (`cp.async.wait_group N`, PTX ISA
    /// §9.7.8.24.5).
    ///
    /// # Safety
    /// Only shared-memory buffers owned by groups older than the newest `N`
    /// groups are complete for the calling thread; synchronize the CTA before
    /// cross-thread reads.
    #[inline(always)]
    pub unsafe fn wait_group<const N: u32>(self) {
        let _ = self;
        isa::cp_async_wait_group::<N>();
    }
}

/// Convert a generic shared-memory pointer to its 32-bit `.shared::cta` address
/// (`cvta.to.shared.u32`, PTX ISA §9.7.11.4).
///
/// # Safety
/// `ptr` must point within the current CTA's shared memory window.
#[inline(always)]
pub unsafe fn shared_addr(ptr: *const u8) -> u32 {
    isa::shared_addr(ptr)
}

/// Issue a 16-byte L1-bypassing global-to-shared async copy
/// (`cp.async.cg.shared.global [smem], [gmem], 16`, PTX ISA §9.7.8.24.2).
///
/// # Safety
/// `smem_addr` must be a 16-byte-aligned `.shared` address and `gmem_ptr` must
/// be a 16-byte-aligned readable pointer to 16 valid global bytes. Commit via
/// [`cp_async_commit`] and linearly consume the returned [`InFlight`] before
/// reading the destination.
#[inline(always)]
pub unsafe fn cp_async_cg_16(smem_addr: u32, gmem_ptr: *const u8) {
    isa::cp_async_cg_16(smem_addr, gmem_ptr);
}

/// Commit all prior uncommitted `cp.async` copies issued by this thread into a
/// tracked group (`cp.async.commit_group`, PTX ISA §9.7.8.24.4) and mint its
/// linear [`InFlight`] capability token.
///
/// # Safety
/// Must be paired with a subsequent linear wait on the returned [`InFlight`].
#[inline(always)]
pub unsafe fn cp_async_commit() -> InFlight {
    isa::cp_async_commit();
    InFlight { _private: () }
}

/// Warp-cooperative load of four 8×8 `b16` matrices from `.shared` memory
/// (`ldmatrix.sync.aligned.m8n8.x4.shared.b16`, PTX ISA §9.7.16.4.4).
///
/// # Safety
/// All 32 warp lanes must execute convergently with valid 16-byte-aligned
/// `.shared` row addresses.
#[inline(always)]
pub unsafe fn ldmatrix_x4(smem_addr: u32) -> [u32; 4] {
    isa::ldmatrix_x4(smem_addr)
}

/// Warp-cooperative transposed load of four 8×8 `b16` matrices from `.shared`
/// memory (`ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16`, PTX ISA
/// §9.7.16.4.4).
///
/// # Safety
/// All 32 warp lanes must execute convergently with valid 16-byte-aligned
/// `.shared` row addresses.
#[inline(always)]
pub unsafe fn ldmatrix_x4_trans(smem_addr: u32) -> [u32; 4] {
    isa::ldmatrix_x4_trans(smem_addr)
}

/// Warp-cooperative load of two 8×8 `b16` matrices from `.shared` memory
/// (`ldmatrix.sync.aligned.m8n8.x2.shared.b16`, PTX ISA §9.7.16.4.4).
///
/// # Safety
/// All 32 warp lanes must execute convergently; lanes 0..15 (and all 32 lanes
/// on `sm_75`) must provide valid 16-byte-aligned `.shared` row addresses.
#[inline(always)]
pub unsafe fn ldmatrix_x2(smem_addr: u32) -> [u32; 2] {
    isa::ldmatrix_x2(smem_addr)
}

/// Warp-cooperative transposed load of two 8×8 `b16` matrices from `.shared`
/// memory (`ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16`, PTX ISA
/// §9.7.16.4.4).
///
/// # Safety
/// Same warp-convergence and 16-byte `.shared` alignment contract as
/// [`ldmatrix_x2`].
#[inline(always)]
pub unsafe fn ldmatrix_x2_trans(smem_addr: u32) -> [u32; 2] {
    isa::ldmatrix_x2_trans(smem_addr)
}

/// Warp-wide value-equality bitmask (`match.any.sync.b32`, PTX ISA §9.7.13.6,
/// `sm_70+`). All 32 lanes must execute convergently.
#[inline(always)]
pub fn match_any(value: u32) -> u32 {
    isa::match_any(value)
}

/// Convert one `f32` value to raw 19-bit TF32 register bits with
/// round-to-nearest away (`cvt.rna.tf32.f32`, PTX ISA §9.7.9, `sm_80+`).
#[inline(always)]
pub fn cvt_tf32(value: f32) -> u32 {
    isa::cvt_tf32(value)
}

/// Fast single-instruction hardware SFU exponential (`ex2.approx.ftz.f32(x *
/// log2(e))`).
#[inline(always)]
pub fn exp_approx(value: f32) -> f32 {
    isa::exp_approx(value)
}

/// Round-to-nearest-even conversion from IEEE-754 `f32` to `bf16` raw bits.
#[inline(always)]
pub fn cvt_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0;
    }
    let rounding = 0x7fff_u32.wrapping_add((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// Zero-cost widening from `bf16` raw bits to IEEE-754 `f32`.
#[inline(always)]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Warp-wide execution + shared-memory barrier (`bar.warp.sync 0xffffffff`).
///
/// # Safety
/// All 32 lanes in the warp must execute convergently.
#[inline(always)]
pub unsafe fn sync_warp() {
    isa::sync_warp();
}

/// Global-memory atomic fetch-add on `u32` (`atom.global.add.u32`).
///
/// # Safety
/// `ptr` must be a valid 4-byte-aligned global device pointer.
#[inline(always)]
pub unsafe fn atomic_add_u32(ptr: *mut u32, val: u32) -> u32 {
    isa::atomic_add_u32(ptr, val)
}

/// Owned, move-only 16×8 warp Tensor Core accumulator fragment (`[f32; 4]` per
/// lane).
///
/// Pure value-passing FBIP discipline: every MMA step and fused register
/// epilogue consumes `self` by value and returns the updated `Self`, preventing
/// stale accumulator aliases and lowering cleanly to 4 SSA `.f32` registers
/// (`0` spills).
#[repr(transparent)]
#[must_use = "MmaTile accumulator fragment must be consumed or written out"]
pub struct MmaTile([f32; 4]);

impl MmaTile {
    /// Create a zero-initialized accumulator fragment.
    #[inline(always)]
    pub const fn zero() -> Self {
        Self([0.0; 4])
    }

    /// Construct an accumulator fragment from 4 lane-owned `f32` registers.
    #[inline(always)]
    pub const fn from_regs(regs: [f32; 4]) -> Self {
        Self(regs)
    }

    /// Consume the fragment and extract its 4 lane-owned `f32` registers in
    /// standard `m16n8` PTX C/D layout: `(r0, c0), (r0, c0+1), (r0+8, c0),
    /// (r0+8, c0+1)`.
    #[inline(always)]
    pub const fn into_regs(self) -> [f32; 4] {
        self.0
    }

    /// Warp-synchronous FP16 Tensor Core MMA: `D = A * B + C` (`m16n8k16`,
    /// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, PTX ISA
    /// §9.7.16.5.14).
    ///
    /// # Safety
    /// All 32 lanes in the warp must execute convergently with fragments in the
    /// PTX `m16n8k16.row.col` register layout. Requires `sm_80+`.
    #[inline(always)]
    pub unsafe fn mma_f16(self, a: [u32; 4], b: [u32; 2]) -> Self {
        Self(isa::mma_f16(self.0, a, b))
    }

    /// Warp-synchronous BF16 Tensor Core MMA: `D = A * B + C` (`m16n8k16`,
    /// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, PTX ISA
    /// §9.7.16.5.14).
    ///
    /// # Safety
    /// All 32 lanes in the warp must execute convergently with BF16 fragments
    /// in PTX `m16n8k16.row.col` register layout. Requires `sm_80+`.
    #[inline(always)]
    pub unsafe fn mma_bf16(self, a: [u32; 4], b: [u32; 2]) -> Self {
        Self(isa::mma_bf16(self.0, a, b))
    }

    /// Warp-synchronous TF32 Tensor Core MMA: `D = A * B + C` (`m16n8k8`,
    /// `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`, PTX ISA
    /// §9.7.16.5.14).
    ///
    /// # Safety
    /// All 32 lanes in the warp must execute convergently with `a` and `b`
    /// produced by [`cvt_tf32`] in PTX `m16n8k8.row.col` layout. Requires
    /// `sm_80+`.
    #[inline(always)]
    pub unsafe fn mma_tf32(self, a: [u32; 4], b: [u32; 2]) -> Self {
        Self(isa::mma_tf32(self.0, a, b))
    }

    /// Apply a fused elementwise epilogue in registers before storing out.
    #[inline(always)]
    pub fn epilogue(self, mut f: impl FnMut(f32) -> f32) -> Self {
        let [c0, c1, c2, c3] = self.0;
        Self([f(c0), f(c1), f(c2), f(c3)])
    }
}

#[cfg(test)]
#[path = "ptx/tests.rs"]
mod tests;
