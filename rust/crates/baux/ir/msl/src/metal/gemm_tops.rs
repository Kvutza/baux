//! Metal 4 split-K TensorOps (`matmul2d`) GEMM kernel emitter.

use alloc::string::{String, ToString};

use super::super::uop::{KernelSpec, Pattern};
use super::emit::{buf, fill, signature_ex, tiles};

use crate::shaders::GEMM_SPLITK;

pub(super) fn splitk_gemm(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::Gemm {
        a_buf,
        b_buf,
        c_buf,
        ..
    } = p
    else {
        return String::new();
    };
    let sc = spec.schedule;
    let bm = tiles(sc.bm);
    let bn = tiles(sc.bn);
    let bk = if sc.bk >= 16 && sc.bk.is_multiple_of(16) {
        sc.bk
    } else {
        0
    };
    let nsg = (sc.threads / 32).max(1);
    let relax = if sc.relax_fp { "true" } else { "false" };
    let sw_lim = if sc.swizzle_log == 0 {
        4u32
    } else {
        1u32 << sc.swizzle_log.min(3)
    };
    let minor_m = if sc.minor_m { "true" } else { "false" };
    let mut s = signature_ex(
        spec,
        &[
            "uint3 tg [[threadgroup_position_in_grid]]",
            "uint tid [[thread_index_in_threadgroup]]",
        ],
        &[*a_buf, *b_buf],
    );
    s.push_str(&fill(
        GEMM_SPLITK,
        &[
            ("@BM@", &bm.to_string()),
            ("@BN@", &bn.to_string()),
            ("@BK@", &bk.to_string()),
            ("@NSG@", &nsg.to_string()),
            ("@T@", &sc.threads.to_string()),
            ("@RELAX@", relax),
            ("@MINOR_M@", minor_m),
            ("@SW_LIM@", &sw_lim.to_string()),
            ("@ATY@", super::emit::metal_ty(spec.bufs[*a_buf].dtype)),
            ("@BTY@", super::emit::metal_ty(spec.bufs[*b_buf].dtype)),
            ("@AB@", &buf(spec, *a_buf)),
            ("@BB@", &buf(spec, *b_buf)),
            ("@CB@", &buf(spec, *c_buf)),
        ],
    ));
    s
}
