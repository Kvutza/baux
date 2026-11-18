use cuda_device::{ptx_asm, thread, warp};

#[inline(always)]
pub(super) fn half(bits: u16) -> f32 {
    f16::from_bits(bits) as f32
}

#[inline(always)]
pub(super) fn bits(value: f32) -> u16 {
    (value as f16).to_bits()
}

#[inline(always)]
pub(super) fn pack_half(lo: f32, hi: f32) -> u32 {
    u32::from(bits(lo)) | (u32::from(bits(hi)) << 16)
}

#[inline(always)]
pub(super) unsafe fn load_v4(ptr: *const f32) -> [f32; 4] {
    let v0: f32;
    let v1: f32;
    let v2: f32;
    let v3: f32;
    ptx_asm!(
        "ld.cs.v4.f32 {%0, %1, %2, %3}, [%4];",
        out("=f") v0,
        out("=f") v1,
        out("=f") v2,
        out("=f") v3,
        in("l") ptr as u64,
    );
    [v0, v1, v2, v3]
}

#[inline(always)]
pub(super) unsafe fn store_v4(ptr: *mut f32, v: [f32; 4]) {
    ptx_asm!(
        "st.cs.v4.f32 [%0], {%1, %2, %3, %4};",
        in("l") ptr as u64,
        in("f") v[0],
        in("f") v[1],
        in("f") v[2],
        in("f") v[3],
    );
}

#[inline(always)]
pub(super) unsafe fn load_h4(ptr: *const u16) -> [f32; 4] {
    let p0: u32;
    let p1: u32;
    ptx_asm!(
        "ld.cs.v2.u32 {%0, %1}, [%2];",
        out("=r") p0,
        out("=r") p1,
        in("l") ptr as u64,
    );
    [
        half((p0 & 0xffff) as u16),
        half((p0 >> 16) as u16),
        half((p1 & 0xffff) as u16),
        half((p1 >> 16) as u16),
    ]
}

#[inline(always)]
pub(super) unsafe fn store_h4(ptr: *mut u16, v: [f32; 4]) {
    let p0 = pack_half(v[0], v[1]);
    let p1 = pack_half(v[2], v[3]);
    ptx_asm!(
        "st.cs.v2.u32 [%0], {%1, %2};",
        in("l") ptr as u64,
        in("r") p0,
        in("r") p1,
    );
}

/// PTX ISA 9.5 §9.7.16.5.14 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`
/// (PTX 6.5+, `sm_75+`).
#[inline(always)]
pub(super) unsafe fn mma_f16(c: [f32; 4], a: [u32; 2], b: u32) -> [f32; 4] {
    let d0: f32;
    let d1: f32;
    let d2: f32;
    let d3: f32;
    ptx_asm!(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};",
        out("=f") d0,
        out("=f") d1,
        out("=f") d2,
        out("=f") d3,
        in("r") a[0],
        in("r") a[1],
        in("r") b,
        in("f") c[0],
        in("f") c[1],
        in("f") c[2],
        in("f") c[3],
        options(register_only),
    );
    [d0, d1, d2, d3]
}

/// Warp-shuffle butterfly reduction (`shfl.sync.bfly.b32`) + single-barrier
/// 8-warp cross-block reduction for 256-thread blocks.
#[inline(always)]
pub(super) unsafe fn block_sum(warp_sums: *mut f32, tid: u32, value: f32) -> f32 {
    let lane = tid & 31;
    let wid = tid >> 5;
    let sum = warp::reduce_sum_f32(value);
    if lane == 0 {
        warp_sums.add(wid as usize).write(sum);
    }
    thread::sync_threads();
    if wid == 0 {
        let partial = if lane < 8 {
            warp_sums.add(lane as usize).read()
        } else {
            0.0
        };
        warp::reduce_sum_f32(partial)
    } else {
        0.0
    }
}

#[inline(always)]
pub(crate) fn tri_decode(k: u32) -> (u32, u32) {
    let mut r = (((8.0_f32 * (k as f32) + 1.0_f32).sqrt() - 1.0_f32) * 0.5_f32) as u32;
    while (r + 1) * (r + 2) / 2 <= k {
        r += 1;
    }
    while r * (r + 1) / 2 > k {
        r -= 1;
    }
    (r, k - r * (r + 1) / 2)
}

#[inline(always)]
pub(super) unsafe fn stage_acc(
    mirror: *mut u16,
    warp_m: u32,
    warp_n: u32,
    lane: u32,
    c0: [u16; 4],
    c1: [u16; 4],
) {
    let group = lane >> 2;
    let tig = lane & 3;
    let r0 = warp_m * 16 + group;
    let r1 = r0 + 8;
    let col0 = warp_n * 16 + (tig << 1);
    let col1 = col0 + 8;
    mirror.add((r0 * 33 + col0) as usize).write(c0[0]);
    mirror.add((r0 * 33 + col0 + 1) as usize).write(c0[1]);
    mirror.add((r1 * 33 + col0) as usize).write(c0[2]);
    mirror.add((r1 * 33 + col0 + 1) as usize).write(c0[3]);
    mirror.add((r0 * 33 + col1) as usize).write(c1[0]);
    mirror.add((r0 * 33 + col1 + 1) as usize).write(c1[1]);
    mirror.add((r1 * 33 + col1) as usize).write(c1[2]);
    mirror.add((r1 * 33 + col1 + 1) as usize).write(c1[3]);
}

#[inline(always)]
pub(super) unsafe fn flush_sym(
    mirror: *const u16,
    dst: *mut u16,
    tid: u32,
    m: u32,
    tr: u32,
    tc: u32,
) {
    let r0 = tr * 32;
    let c0 = tc * 32;
    let mut idx = tid;
    while idx < 1024 {
        let lr = idx >> 5;
        let lc = idx & 31;
        let gr = r0 + lr;
        let gc = c0 + lc;
        if gr < m && gc < m {
            dst.add((gr * m + gc) as usize)
                .write(mirror.add((lr * 33 + lc) as usize).read());
        }
        if tr > tc {
            let mr = c0 + lr;
            let mc = r0 + lc;
            if mr < m && mc < m {
                dst.add((mr * m + mc) as usize)
                    .write(mirror.add((lc * 33 + lr) as usize).read());
            }
        }
        idx += 128;
    }
}

#[inline(always)]
pub(super) unsafe fn flush_rect(
    mirror: *const u16,
    dst: *mut u16,
    tid: u32,
    m: u32,
    n: u32,
    r0: u32,
    c0: u32,
) {
    let mut idx = tid;
    while idx < 1024 {
        let lr = idx >> 5;
        let lc = idx & 31;
        let gr = r0 + lr;
        let gc = c0 + lc;
        if gr < m && gc < n {
            dst.add((gr * n + gc) as usize)
                .write(mirror.add((lr * 33 + lc) as usize).read());
        }
        idx += 128;
    }
}
