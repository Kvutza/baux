//! Static-K and threadgroup-staged Metal 4 `matmul2d` body and cooperative
//! epilogue store builders for [`super::tile_gemm`].

use alloc::format;
use alloc::string::{String, ToString};

use super::super::uop::{DType, Dim, Expr, KernelSpec};
use super::emit::fill;
use super::tile_gemm::{Exts, GemmDesc};

use crate::shaders::GEMM_STATICK;

fn sl_k(name: &str, dim: u32, bk: u32, trans: bool, k_off: &str, coord: &str) -> String {
    if trans {
        format!("{name}.slice<{dim}, {bk}>(int32_t({coord}), int32_t({k_off}))")
    } else {
        format!("{name}.slice<{bk}, {dim}>(int32_t({k_off}), int32_t({coord}))")
    }
}

fn sl_tail(name: &str, dim: u32, trans: bool, k_off: &str, coord: &str) -> String {
    if trans {
        format!("{name}.slice<{dim}, dynamic_extent>(int32_t({coord}), int32_t({k_off}))")
    } else {
        format!("{name}.slice<dynamic_extent, {dim}>(int32_t({k_off}), int32_t({coord}))")
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn coop_store(
    spec: &KernelSpec,
    mn: (Dim, Dim),
    c_dt: DType,
    accum: bool,
    alpha_param: Option<usize>,
    epilogue: Option<&Expr>,
    op_nm: &str,
    a_nm: &str,
    b_nm: &str,
) -> String {
    use super::expr::{Cx, LetHoist, expr};
    if epilogue.is_some_and(Expr::needs_coords) {
        return String::from("            res.store(c_t);\n");
    }
    if c_dt == DType::F32 && !accum && alpha_param.is_none() && epilogue.is_none() {
        return String::from("            res.store(c_tile);\n");
    }
    let c_ty = super::emit::metal_ty(c_dt);
    let alpha_decl = alpha_param.map_or_else(String::new, |ap| {
        format!(
            "            const float alpha = float(arg.{});\n",
            spec.scalars[ap].name
        )
    });
    let acc_init = if alpha_param.is_some() {
        "res[i] * alpha"
    } else {
        "res[i]"
    };
    let (ep_stmts, ep_val) = if let Some(ep) = epilogue {
        let ep_cx = Cx {
            idx: "0u",
            row: "0u",
            col: "0u",
            rc: "0u",
            brc: "0u",
            red: "0.0f",
            acc: "acc_v",
            rows: mn.0,
            cols: mn.1,
            inner: None,
            row_only: false,
        };
        let mut h = LetHoist::inline();
        let v = expr(spec, ep, &ep_cx, &mut h);
        (h.take(), v)
    } else {
        (String::new(), String::from("acc_v"))
    };
    let out_decl = format!(
        "            auto out_c = {op_nm}.template get_destination_cooperative_tensor<decltype({a_nm}), decltype({b_nm}), {c_ty}>();\n"
    );
    let load_c = if accum {
        "            out_c.load(c_tile);\n"
    } else {
        ""
    };
    let rhs = if accum {
        format!("float(out_c[i]) + ({ep_val})")
    } else {
        ep_val
    };
    format!(
        "{out_decl}{load_c}{alpha_decl}\
         \x20           for (uint i = 0u; i < res.get_capacity(); ++i) {{ if (res.is_valid_element(i)) {{ float acc_v = {acc_init}; {ep_stmts}out_c[i] = {c_ty}({rhs}); }} }}\n\
         \x20           out_c.store(c_tile);\n"
    )
}

pub(super) fn k_body(
    gd: &GemmDesc,
    ex: &Exts,
    nsg: u32,
    relax: &str,
    need_c: bool,
    store_fast: &str,
    store_tail: &str,
) -> String {
    let (bm, bn, bk) = (gd.bm, gd.bn, gd.bk);
    let (ta, tb) = gd.op.trans();
    let c_fast = if need_c {
        format!("        auto c_tile = c.slice<{bn}, {bm}>(int32_t(n0), int32_t(m0));\n")
    } else {
        String::new()
    };
    let c_slow = if need_c {
        String::from("        auto c_tile = c.slice(int32_t(n0), int32_t(m0));\n")
    } else {
        String::new()
    };
    fill(
        GEMM_STATICK,
        &[
            ("@BM@", &bm.to_string()),
            ("@BN@", &bn.to_string()),
            ("@BK@", &bk.to_string()),
            ("@TA@", if ta { "true" } else { "false" }),
            ("@TB@", if tb { "true" } else { "false" }),
            ("@RELAX@", relax),
            ("@NSG@", &nsg.to_string()),
            ("@C_FAST@", &c_fast),
            ("@C_SLOW@", &c_slow),
            ("@A0@", &sl_k("a", bm, bk, ta, "0u", "m0")),
            ("@B0@", &sl_k("b", bn, bk, !tb, "0u", "n0")),
            ("@AK@", &sl_k("a", bm, bk, ta, "k0", "m0")),
            ("@BK_T@", &sl_k("b", bn, bk, !tb, "k0", "n0")),
            ("@AT@", &sl_tail("a", bm, ta, "k0", "m0")),
            ("@BT@", &sl_tail("b", bn, !tb, "k0", "n0")),
            ("@A_FAST@", &ex.a_fast),
            ("@B_FAST@", &ex.b_fast),
            ("@A_SLOW@", &ex.a_slow),
            ("@B_SLOW@", &ex.b_slow),
            ("@STORE_FAST@", store_fast),
            ("@STORE_TAIL@", store_tail),
        ],
    )
}
