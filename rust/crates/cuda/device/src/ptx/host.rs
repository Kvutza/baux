//! Pure-Rust CPU fallbacks for host analysis and unit tests (`#![no_std]`
//! clean).

#[inline(always)]
pub(super) unsafe fn shared_addr(ptr: *const u8) -> u32 {
    ptr as usize as u32
}

#[inline(always)]
pub(super) unsafe fn cp_async_cg_16(_smem_addr: u32, _gmem_ptr: *const u8) {}

#[inline(always)]
pub(super) unsafe fn cp_async_commit() {}

#[inline(always)]
pub(super) unsafe fn cp_async_wait_all() {}

#[inline(always)]
pub(super) unsafe fn cp_async_wait_group<const N: u32>() {}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x4(_smem_addr: u32) -> [u32; 4] {
    [0; 4]
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x4_trans(_smem_addr: u32) -> [u32; 4] {
    [0; 4]
}

#[inline(always)]
pub(super) unsafe fn atomic_add_u32(ptr: *mut u32, val: u32) -> u32 {
    let old = *ptr;
    *ptr = old.wrapping_add(val);
    old
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x2(_smem_addr: u32) -> [u32; 2] {
    [0; 2]
}

#[inline(always)]
pub(super) unsafe fn ldmatrix_x2_trans(_smem_addr: u32) -> [u32; 2] {
    [0; 2]
}

#[inline(always)]
pub(super) fn match_any(_value: u32) -> u32 {
    1
}

/// Exact IEEE-754 round-to-nearest-away (`cvt.rna.tf32.f32`) to 19-bit TF32.
///
/// Subnormals flush to signed zero per PTX ISA §9.7.9; NaNs canonicalize to
/// quiet NaN (`0x7fc0_0000`); infinities are preserved; normal values round
/// away from zero on exact half-ULP ties at bit 12 (`0x1000`).
#[inline(always)]
pub(super) fn cvt_tf32(value: f32) -> u32 {
    let bits = value.to_bits();
    let exp = bits & 0x7f80_0000;
    if exp == 0x7f80_0000 {
        return if (bits & 0x007f_ffff) != 0 {
            0x7fc0_0000
        } else {
            bits & 0xff80_0000
        };
    }
    if exp == 0 {
        return bits & 0x8000_0000;
    }
    bits.wrapping_add(0x1000) & 0xffff_e000
}

#[inline(always)]
pub(super) fn exp_approx(value: f32) -> f32 {
    value.exp()
}

#[inline(always)]
fn unpack_f16(word: u32) -> (f32, f32) {
    let lo = f16::from_bits(word as u16) as f32;
    let hi = f16::from_bits((word >> 16) as u16) as f32;
    (lo, hi)
}

/// Deterministic single-lane host fallback for `m16n8k16` FP16 MMA.
///
/// Full warp-cooperative `m16n8k16` execution requires 32 lanes; this host
/// fallback computes the lane's local inner products without panicking.
#[inline(always)]
pub(super) unsafe fn mma_f16(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let (a00, a01) = unpack_f16(a[0]);
    let (a10, a11) = unpack_f16(a[1]);
    let (a20, a21) = unpack_f16(a[2]);
    let (a30, a31) = unpack_f16(a[3]);
    let (b00, b01) = unpack_f16(b[0]);
    let (b10, b11) = unpack_f16(b[1]);
    let d0 = a00 * b00 + a01 * b01 + a20 * b10 + a21 * b11 + c[0];
    let d1 = a00 * b00 + a01 * b01 + a20 * b10 + a21 * b11 + c[1];
    let d2 = a10 * b00 + a11 * b01 + a30 * b10 + a31 * b11 + c[2];
    let d3 = a10 * b00 + a11 * b01 + a30 * b10 + a31 * b11 + c[3];
    [d0, d1, d2, d3]
}

#[inline(always)]
fn unpack_bf16(word: u32) -> (f32, f32) {
    let lo = f32::from_bits((word & 0xffff) << 16);
    let hi = f32::from_bits(word & 0xffff_0000);
    (lo, hi)
}

#[inline(always)]
pub(super) unsafe fn sync_warp() {}

#[inline(always)]
pub(super) unsafe fn mma_bf16(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let (a00, a01) = unpack_bf16(a[0]);
    let (a10, a11) = unpack_bf16(a[1]);
    let (a20, a21) = unpack_bf16(a[2]);
    let (a30, a31) = unpack_bf16(a[3]);
    let (b00, b01) = unpack_bf16(b[0]);
    let (b10, b11) = unpack_bf16(b[1]);
    let top = a00 * b00 + a01 * b01 + a20 * b10 + a21 * b11;
    let bot = a10 * b00 + a11 * b01 + a30 * b10 + a31 * b11;
    [top + c[0], top + c[1], bot + c[2], bot + c[3]]
}

/// Deterministic single-lane host fallback for `m16n8k8` TF32 MMA.
#[inline(always)]
pub(super) unsafe fn mma_tf32(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let a0 = f32::from_bits(a[0] & 0xffff_e000);
    let a1 = f32::from_bits(a[1] & 0xffff_e000);
    let a2 = f32::from_bits(a[2] & 0xffff_e000);
    let a3 = f32::from_bits(a[3] & 0xffff_e000);
    let b0 = f32::from_bits(b[0] & 0xffff_e000);
    let b1 = f32::from_bits(b[1] & 0xffff_e000);
    let top = a0 * b0 + a2 * b1;
    let bot = a1 * b0 + a3 * b1;
    [top + c[0], top + c[1], bot + c[2], bot + c[3]]
}
