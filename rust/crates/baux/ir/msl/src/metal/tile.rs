//! Shared simdgroup 8x8 tile layout and multiply-accumulate loop builders for
//! Metal GEMM.

use alloc::format;
use alloc::string::String;

use super::super::uop::TileSchedule;

pub(super) struct GemmTile {
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub t: u32,
    pub fm_tot: u32,
    pub fn_tot: u32,
    pub sg_m: u32,
    pub sg_n: u32,
    pub tm: u32,
    pub tn: u32,
    pub exact: bool,
    pub a_rows: u32,
    pub a_cols: u32,
    pub b_rows: u32,
    pub b_cols: u32,
    pub lda: u32,
    pub ldb: u32,
    pub a_sz: u32,
    pub sh_sz: u32,
}

fn tile_dim(n: u32) -> u32 {
    n.max(1).div_ceil(8) * 8
}

fn sg_grid(fm: u32, fn_: u32, nsg: u32) -> (u32, u32) {
    let mut best = None;
    for sm in 1..=nsg {
        if !nsg.is_multiple_of(sm) {
            continue;
        }
        let sn = nsg / sm;
        if sm <= fm && sn <= fn_ {
            let (tm, tn) = (fm.div_ceil(sm), fn_.div_ceil(sn));
            let score = (tm * tn, tm + tn);
            if best.is_none_or(|(bs, _, _)| score < bs) {
                best = Some((score, sm, sn));
            }
        }
    }
    if let Some((_, sm, sn)) = best {
        return (sm, sn);
    }
    let sm = fm.min(nsg).max(1);
    let sn = fn_.min(nsg / sm).max(1);
    (sm, sn)
}

pub(super) fn gemm_tile(sc: TileSchedule, trans_a: bool, trans_b: bool) -> GemmTile {
    let (bm, bn, bk) = (tile_dim(sc.bm), tile_dim(sc.bn), tile_dim(sc.bk));
    let t = sc.threads;
    let nsg = (t / 32).max(1);
    let (fm_tot, fn_tot) = (bm / 8, bn / 8);
    let (sg_m, sg_n) = sg_grid(fm_tot, fn_tot, nsg);
    let (tm, tn) = (fm_tot.div_ceil(sg_m), fn_tot.div_ceil(sg_n));
    let exact = sg_m * tm == fm_tot && sg_n * tn == fn_tot && sg_m * sg_n == nsg;
    let pad = sc.smem_pad.max(4).next_multiple_of(4);
    let (a_rows, a_cols) = if trans_a { (bk, bm) } else { (bm, bk) };
    let (b_rows, b_cols) = if trans_b { (bn, bk) } else { (bk, bn) };
    let (lda, ldb) = (a_cols + pad, b_cols + pad);
    let (a_sz, b_sz) = (a_rows * lda, b_rows * ldb);
    GemmTile {
        bm,
        bn,
        bk,
        t,
        fm_tot,
        fn_tot,
        sg_m,
        sg_n,
        tm,
        tn,
        exact,
        a_rows,
        a_cols,
        b_rows,
        b_cols,
        lda,
        ldb,
        a_sz,
        sh_sz: (a_sz + b_sz).max(nsg * 64),
    }
}

pub(super) fn acc_decls(tm: u32, tn: u32) -> String {
    let mut acc = String::new();
    for i in 0..tm {
        for j in 0..tn {
            acc.push_str(&format!(
                "    simdgroup_float8x8 acc_{i}_{j} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            ));
        }
    }
    acc
}

pub(super) fn mac_loop(gt: &GemmTile, trans_a: bool, trans_b: bool) -> String {
    let mut s = String::new();
    s.push_str("        #pragma unroll\n");
    s.push_str(&format!(
        "        for (uint kk = 0u; kk < {}u; kk += 8u) {{\n",
        gt.bk
    ));
    if !gt.exact {
        s.push_str(&format!("            if (sg_r < {}u) {{\n", gt.sg_m));
    }
    for j in 0..gt.tn {
        s.push_str(&format!("            simdgroup_float8x8 fb_{j};\n"));
        let fn_e = format!("(sg_c * {}u + {j}u)", gt.tn);
        let lb = if trans_b {
            format!(
                "simdgroup_load(fb_{j}, Bs + {fn_e} * 8u * {}u + kk, {}u, ulong2(0), true);",
                gt.ldb, gt.ldb
            )
        } else {
            format!(
                "simdgroup_load(fb_{j}, Bs + kk * {}u + {fn_e} * 8u, {}u);",
                gt.ldb, gt.ldb
            )
        };
        if gt.exact {
            s.push_str(&format!("            {lb}\n"));
        } else {
            s.push_str(&format!(
                "            if ({fn_e} < {}u) {{ {lb} }}\n",
                gt.fn_tot
            ));
        }
    }
    for i in 0..gt.tm {
        let fm_e = format!("(sg_r * {}u + {i}u)", gt.tm);
        let la = if trans_a {
            format!(
                "simdgroup_load(fa, As + kk * {}u + {fm_e} * 8u, {}u, ulong2(0), true);",
                gt.lda, gt.lda
            )
        } else {
            format!(
                "simdgroup_load(fa, As + {fm_e} * 8u * {}u + kk, {}u);",
                gt.lda, gt.lda
            )
        };
        if gt.exact {
            s.push_str("            {\n");
        } else {
            s.push_str(&format!("            if ({fm_e} < {}u) {{\n", gt.fm_tot));
        }
        s.push_str(&format!("                simdgroup_float8x8 fa; {la}\n"));
        for jj in 0..gt.tn {
            // MLX steel serpentine traversal preserves B-fragment register
            // locality.
            let j = if i % 2 == 1 { gt.tn - 1 - jj } else { jj };
            if gt.exact {
                s.push_str(&format!(
                    "                simdgroup_multiply_accumulate(acc_{i}_{j}, fa, fb_{j}, acc_{i}_{j});\n"
                ));
            } else {
                let fn_e = format!("(sg_c * {}u + {j}u)", gt.tn);
                s.push_str(&format!(
                    "                if ({fn_e} < {}u) simdgroup_multiply_accumulate(acc_{i}_{j}, fa, fb_{j}, acc_{i}_{j});\n",
                    gt.fn_tot
                ));
            }
        }
        s.push_str("            }\n");
    }
    if !gt.exact {
        s.push_str("            }\n");
    }
    s.push_str("        }\n");
    s
}
