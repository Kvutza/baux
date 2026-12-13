use alloc::vec;

use super::ArgKind::{Belief, Gemm};
use super::{Access, Contract, Elem, GridKind, Scale, mm, p_fmt, rd, rw, slot, spec, wr};
use crate::semantics::autotune::HardwareCaps;

contract_set! {
    /// Verified contracts for all 29 BO-EP solver kernels (`boep_solver.metal`).
    SolverContracts {
        spd_row, spd_red, spd_app, bgemm_nn, bgemm_nt, bgemm_tn, norm_hh, norm_hf, res0,
        step_r, upd_p, upd_b, rms_pull, unrope, mhc_rms, mhc_init, mhc_branch, mhc_step,
        mhc_sum, rt_sigm, vec_add, axpby, rnorm_hh, rnorm_ghh, rres0, rstep, rcgls_u,
        rcgls_g, rpull, rgather,
    }
}

impl SolverContracts {
    pub fn new(bm: u32, bn: u32, sg: u32) -> Self {
        let g3 = GridKind::Tile3D { bx: bn, by: bm };
        let gtg = sg * 32;
        let bg = |name| {
            spec(
                name,
                sl![rd "a" F32, rd "b" F32, wr "c" F32],
                Belief,
                gtg,
                0,
                g3,
            )
        };
        let flat = |name, slots, tile| spec(name, slots, Belief, 256, 0, GridKind::Flat { tile });
        let t2 =
            |name, slots, bx, by| spec(name, slots, Belief, 256, 0, GridKind::Tile2D { bx, by });
        let rcsr = |name| {
            let slots = sl![rd "a" F32, rd "b" F32, rd "r_off" U32, rd "r_load" U32, wr "out" F32];
            spec(name, slots, Belief, gtg, 0, g3)
        };
        Self {
            spd_row: t2(
                "boep_spd_row_stats",
                sl![rd "mat" F32, wr "row_stats" F32],
                1,
                1,
            ),
            spd_red: flat(
                "boep_spd_reduce",
                sl![rd "row_stats" F32, wr "mat_stats" F32],
                1,
            ),
            spd_app: flat(
                "boep_spd_apply",
                sl![rd "src" F32, rd "mat_stats" F32, wr "dst" F32, wr "p_buf" F32],
                256,
            ),
            bgemm_nn: bg("boep_bgemm_nn_f32"),
            bgemm_nt: bg("boep_bgemm_nt_f32"),
            bgemm_tn: bg("boep_bgemm_tn_f32"),
            norm_hh: t2(
                "boep_cgls_norm_hh",
                sl![rd "x" F16, rd "y" F16, wr "x_hat" F32, wr "r" F32],
                1,
                1,
            ),
            norm_hf: t2(
                "boep_cgls_norm_hf",
                sl![rd "x" F16, rd "y" F32, wr "x_hat" F32, wr "r" F32],
                1,
                1,
            ),
            res0: t2(
                "boep_cgls_res0",
                sl![rw "r" F32, rd "u" F32, wr "r2" F32, wr "y2" F32],
                64,
                1,
            ),
            step_r: t2(
                "boep_cgls_step_r",
                sl![rw "r" F32, rd "u" F32, rw "r2" F32, rd "y2" F32, wr "alpha" F32],
                64,
                1,
            ),
            upd_p: t2(
                "boep_cgls_upd_p",
                sl![
                    rd "g" F32, rw "p" F32, rd "r2" F32, rd "y2" F32, rw "g2" F32,
                    wr "alpha" F32, rd "z" F32
                ],
                1,
                1,
            ),
            upd_b: flat(
                "boep_cgls_upd_b",
                sl![rw "b_mat" F32, rd "p" F32, rd "alpha" F32],
                256,
            ),
            rms_pull: flat(
                "boep_rms_pull_gen",
                sl![rd "dx" F32, rd "x_norm" F16, rd "weights" F16, rd "inv_rms" F32, wr "dm_out" F32],
                1,
            ),
            unrope: flat(
                "boep_unrope_gen",
                sl![rd "y_qkv" F16, rd "phases" F32, wr "y_pre" F16],
                1,
            ),
            mhc_rms: flat(
                "boep_mhc_inv_rms",
                sl![rd "streams" F16, rd "coefs" F32, wr "inv_rms" F32],
                1,
            ),
            mhc_init: flat(
                "boep_mhc_init_streams",
                sl![rd "dm" F32, wr "streams" F32],
                256,
            ),
            mhc_branch: flat(
                "boep_mhc_branch_msg",
                sl![rd "streams" F32, rd "coefs" F32, wr "branch" F32],
                256,
            ),
            mhc_step: flat(
                "boep_mhc_stream_step",
                sl![rd "streams_in" F32, rd "dm" F32, rd "coefs" F32, wr "streams_out" F32],
                256,
            ),
            mhc_sum: flat(
                "boep_mhc_sum_streams",
                sl![rd "streams" F32, wr "dx_in" F32],
                256,
            ),
            rt_sigm: flat(
                "boep_router_sigm_scale",
                sl![rd "rt_tgt" F32, rd "scores" F16, wr "out" F32],
                256,
            ),
            vec_add: flat("boep_vec_add_f32", sl![rw "dst" F32, rd "src" F32], 256),
            axpby: flat(
                "boep_axpby_f32",
                sl![rd "x" F32, rd "y" F32, wr "dst" F32],
                256,
            ),
            rnorm_hh: t2(
                "boep_cgls_norm_r_hh",
                sl![
                    rd "x" F16, rd "y" F16, rd "r_off" U32, rd "r_load" U32, rd "r_tok" U32,
                    wr "x_hat" F32, wr "r" F32
                ],
                1,
                1,
            ),
            rnorm_ghh: t2(
                "boep_cgls_norm_r_ghh",
                sl![
                    rd "x" F16, rd "y" F16, rd "r_off" U32, rd "r_load" U32, rd "r_tok" U32,
                    wr "x_hat" F32, wr "r" F32
                ],
                1,
                1,
            ),
            rres0: t2(
                "boep_cgls_res0_r",
                sl![
                    rw "r" F32, rd "u" F32, rd "r_off" U32, rd "r_load" U32, wr "r2" F32,
                    wr "y2" F32
                ],
                64,
                1,
            ),
            rstep: t2(
                "boep_cgls_step_r_r",
                sl![
                    rw "r" F32, rd "u" F32, rd "r_off" U32, rd "r_load" U32, rw "r2" F32,
                    rd "y2" F32, wr "alpha" F32
                ],
                64,
                1,
            ),
            rcgls_u: rcsr("boep_cgls_u_routed"),
            rcgls_g: rcsr("boep_cgls_g_routed"),
            rpull: rcsr("boep_kacz_pull_routed"),
            rgather: flat(
                "boep_routed_gather_add",
                sl![rd "src" F32, rd "r_rows" U32, rw "dst" F32],
                1,
            ),
        }
    }
}

contract_set! {
    /// Verified contracts for all 18 BO-EP belief kernels (`boep_belief.metal`).
    BeliefContracts {
        init, pg_tile, pg_csr, fn_prec, prec_ema, polya, cast_h16, col_sq, rsq_h16, rsq_f32,
        diag_inv, gram_ema, msg_ema, diag_rows, kron_left, kron_right, kron_rms, kron_apply,
    }
}

impl BeliefContracts {
    pub fn new(kron_bm: u32, kron_bn: u32, kron_sg: u32, ro_p_h16: bool) -> Self {
        let p = p_fmt(ro_p_h16);
        let pr = |n| slot(n, p.0, p.1, Access::Read);
        let flat =
            |name, slots, tile, smem| spec(name, slots, Belief, 256, smem, GridKind::Flat { tile });
        let rsq = |name, elem| {
            let slots = vec![
                rd("src", elem),
                rd("r_off", Elem::U32),
                rd("r_load", Elem::U32),
                rw("out_d", Elem::F32),
            ];
            spec(
                name,
                slots,
                Belief,
                256,
                1024,
                GridKind::Tile2D { bx: 64, by: 1 },
            )
        };
        let ktg = kron_sg * 32;
        let kg = GridKind::Tile2D {
            bx: kron_bn,
            by: kron_bm,
        };
        Self {
            init: flat(
                "boep_init_master",
                sl![rd "weights" F16, wr "master" F32, wr "msg" F32],
                256,
                0,
            ),
            pg_tile: flat(
                "boep_pg_prec_tile",
                sl![pr "p_tile", rw "prec_ro" F32],
                64,
                1024,
            ),
            pg_csr: flat(
                "boep_pg_csr_prec",
                sl![
                    rw "prec_ro" F32, rd "uniq" U32, rd "off" U32, rd "cnt" U32, rd "rows" U32,
                    rd "losses" F32
                ],
                256,
                0,
            ),
            fn_prec: flat(
                "boep_fn_prec",
                sl![
                    rd "weights" F16, rd "x_ro" F16, rd "delta" F32, rw "g_fn" F32,
                    rw "prec_fn" F32
                ],
                256,
                0,
            ),
            prec_ema: flat(
                "boep_prec_ema",
                sl![rd "batch_p" F32, rw "ema_p" F32],
                256,
                0,
            ),
            polya: flat(
                "boep_polya_apply",
                sl![
                    wr "weights" F16, rw "master" F32, rw "msg" F32, rd "grad" F32,
                    rd "prec_ema" F32
                ],
                256,
                0,
            ),
            cast_h16: flat("boep_cast_h16", sl![rd "src" F32, wr "dst" F16], 256, 0),
            col_sq: flat("boep_col_sq", sl![rd "src" F32, rw "out_d" F32], 64, 1024),
            rsq_h16: rsq("boep_routed_sq_h16", Elem::F16),
            rsq_f32: rsq("boep_routed_sq_f32", Elem::F32),
            diag_inv: flat(
                "boep_diag_inv",
                sl![rd "batch_d" F32, rw "ema_d" F32, wr "inv_d" F32],
                1,
                1024,
            ),
            gram_ema: flat(
                "boep_gram_ema",
                sl![rd "batch_g" F32, rw "ema_g" F32, wr "a_work" F32],
                256,
                0,
            ),
            msg_ema: flat("boep_msg_ema", sl![rd "raw_g" F32, rw "msg" F32], 1024, 0),
            diag_rows: flat(
                "boep_diag_rows",
                sl![rd "msg" F32, rd "inv_left" F32, wr "out_m" F32],
                1024,
                0,
            ),
            kron_left: spec(
                "boep_kron_left",
                sl![rd "inv_x" F32, rd "msg" F32, wr "out_m" F32],
                Belief,
                ktg,
                0,
                GridKind::Tile3D {
                    bx: kron_bn,
                    by: kron_bm,
                },
            ),
            kron_right: spec(
                "boep_kron_right",
                sl![rd "src" F32, rd "inv_r" F32, wr "out_m" F32],
                Belief,
                ktg,
                0,
                kg,
            ),
            kron_rms: flat(
                "boep_kron_rms",
                sl![rd "dir" F32, rd "inv_right" F32, wr "rms_out" F32],
                1,
                1024,
            ),
            kron_apply: flat(
                "boep_kron_apply",
                sl![
                    wr "weights" F16, rw "master" F32, rd "dir" F32, rd "inv_right" F32,
                    rd "rms_buf" F32
                ],
                256,
                0,
            ),
        }
    }
}

contract_set! {
    /// Verified contracts for all 25 width-generic BO-EP dense kernels (`boep_dense.metal`).
    DenseContracts {
        embed, rms_fwd, lin_hh, lin_hf, rope_fwd, attn_fwd, swiglu_fwd, res_add, em_q, em_kv,
        cell, cross_hf, gram_hh, ro_logits, ro_lse, ro_exp, ro_del, del_acc, ro_lbl, ro_grd,
        grd_acc, lbl_acc, in_acc, neg_h16, scale_f32,
    }
}

impl DenseContracts {
    pub fn new(
        bgemm: (u32, u32, u32),
        del: (u32, u32, u32),
        grd: (u32, u32, u32),
        ro_p_h16: bool,
    ) -> Self {
        use Access::{ReadWriteUnique as Acc, WriteUnique as Set};
        let p = p_fmt(ro_p_h16);
        let h = (Elem::F16, Scale::UNIT);
        let pw = |n| slot(n, p.0, p.1, Access::WriteUnique);
        let flat = |name, slots, tile| spec(name, slots, Belief, 256, 0, GridKind::Flat { tile });
        let lin = |name, out_el| {
            let slots = vec![rd("x", Elem::F16), rd("w", Elem::F16), wr("y", out_el)];
            let grid = GridKind::Tile2D {
                bx: bgemm.1,
                by: bgemm.0,
            };
            spec(name, slots, Belief, bgemm.2 * 32, 0, grid)
        };
        let attn = |name, slots| {
            spec(
                name,
                slots,
                Belief,
                128,
                0,
                GridKind::Tile2D { bx: 32, by: 1 },
            )
        };
        let wide = |name, slots| {
            spec(
                name,
                slots,
                Belief,
                128,
                0,
                GridKind::Tile2D { bx: 64, by: 32 },
            )
        };
        Self {
            embed: flat(
                "boep_embed_gather_gen",
                sl![rd "w" F16, rd "toks" U32, wr "x" F16],
                1,
            ),
            rms_fwd: flat(
                "boep_rms_fwd_gen",
                sl![rd "x" F16, rd "w" F16, wr "xn" F16, wr "ir" F32],
                1,
            ),
            lin_hh: lin("boep_lin_fwd_hh", Elem::F16),
            lin_hf: lin("boep_lin_fwd_hf", Elem::F32),
            rope_fwd: flat("boep_rope_fwd_gen", sl![rw "qkv" F16, rd "ph" F32], 1),
            attn_fwd: attn(
                "boep_dense_attn_fwd",
                sl![rd "qkv" F16, wr "xo" F16, wr "lse" F32],
            ),
            swiglu_fwd: flat("boep_swiglu_fwd_gen", sl![rd "pre" F32, wr "act" F16], 256),
            res_add: flat(
                "boep_res_add_gen",
                sl![rd "a" F16, rd "b" F16, wr "dst" F16],
                256,
            ),
            em_q: attn(
                "boep_em_q_dense",
                sl![
                    rd "qkv" F16, rd "xo" F16, rd "do" F32, rd "lse" F32, rd "ph" F32,
                    wr "dqkv" F32, wr "qdot" F32
                ],
            ),
            em_kv: attn(
                "boep_em_kv_dense",
                sl![
                    rd "qkv" F16, rd "do" F32, rd "lse" F32, rd "qdot" F32, rd "ph" F32,
                    rw "dqkv" F32
                ],
            ),
            cell: spec(
                "boep_cell",
                sl![rd "pre" F32, rd "act" F16, rd "da" F32, wr "dp" F32],
                Gemm,
                256,
                0,
                GridKind::Flat { tile: 4 },
            ),
            cross_hf: wide(
                "boep_cross_hf_gen",
                sl![rd "x" F16, rd "dy" F32, rw "c" F32],
            ),
            gram_hh: wide("boep_gram_hh_gen", sl![rd "x" F16, rw "g" F32]),
            ro_logits: lin("boep_ro_logits_gen", Elem::F16),
            ro_lse: flat(
                "boep_ro_lse_gen",
                sl![rd "log" F16, rd "lbl" U32, wr "lse" F32, wr "loss" F32],
                1,
            ),
            ro_exp: spec(
                "boep_ro_exp_gen",
                sl![rd "log" F16, rd "lse" F32, pw "p"],
                Belief,
                256,
                0,
                GridKind::Tile2D { bx: 1024, by: 1 },
            ),
            ro_del: mm("boep_ro_delta_gen", Belief, p, h, Set, del),
            del_acc: mm("boep_ro_delta_gen_acc", Belief, p, h, Acc, del),
            ro_lbl: flat(
                "boep_ro_add_lbl_gen",
                sl![rw "delta" F32, rd "w" F16, rd "lbl" U32],
                1,
            ),
            ro_grd: mm("boep_ro_grad_gen", Belief, h, p, Set, grd),
            grd_acc: mm("boep_ro_grad_gen_acc", Belief, h, p, Acc, grd),
            lbl_acc: flat(
                "boep_lbl_accum_gen",
                sl![
                    rw "g_ro" F32, rd "uniq" U32, rd "x_ro" F16, rd "off" U32, rd "cnt" U32,
                    rd "rows" U32
                ],
                1,
            ),
            in_acc: flat(
                "boep_in_accum_gen",
                sl![
                    rw "g_ro" F32, rd "uniq" U32, rd "dx_in" F32, rd "off" U32, rd "cnt" U32,
                    rd "rows" U32
                ],
                1,
            ),
            neg_h16: flat("boep_neg_h16_gen", sl![rd "src" F16, wr "dst" F16], 256),
            scale_f32: flat("boep_scale_f32_gen", sl![rw "buf" F32], 256),
        }
    }
}

contract_set! {
    /// Verified contracts for routed MoE, readout tail, and chain dispatches
    /// (`bayes_op.metal`, `wake.metal`, `boep_tensorops.metal`).
    RoutedContracts {
        projp, lacc, tgat, inacc, cell, em_rt, cross, gemm, t_cross, rdg, rxz,
        rxz_ema, rbs, rpull, rcell, rgug,
    }
}

impl RoutedContracts {
    pub fn new() -> Self {
        let g = |name, slots, threads, grid| spec(name, slots, Gemm, threads, 0, grid);
        let flat = GridKind::Flat { tile: 1 };
        let t2 = |b| GridKind::Tile2D { bx: b, by: b };
        let t2w = GridKind::Tile2D { bx: 64, by: 32 };
        let t3 = GridKind::Tile3D { bx: 32, by: 32 };
        let t3r = GridKind::Tile3D { bx: 32, by: 1 };
        Self {
            projp: g(
                "boep_proj_perp",
                sl![rw "delta" F32, rd "x_ro" F16, rd "w" F16, rd "lbl" U32],
                256,
                flat,
            ),
            lacc: g(
                "boep_lbl_accum",
                sl![
                    rw "g_ro" F32, rd "uniq" U32, rd "x_ro" F16, rd "off" U32, rd "cnt" U32,
                    rd "rows" U32
                ],
                256,
                flat,
            ),
            tgat: g(
                "boep_tok_gather",
                sl![rd "w" F16, rd "toks" U32, wr "x0" F16],
                256,
                flat,
            ),
            inacc: g(
                "boep_in_accum",
                sl![
                    rw "g_ro" F32, rd "uniq" U32, rd "dx_in" F32, rd "off" U32, rd "cnt" U32,
                    rd "rows" U32
                ],
                256,
                flat,
            ),
            cell: g(
                "boep_cell_h16",
                sl![rd "pre" F16, rd "act" F16, rd "da" F32, wr "dp" F32],
                256,
                GridKind::Flat { tile: 4 },
            ),
            em_rt: g(
                "em_router_tgt",
                sl![
                    rd "r_out" F16, rd "r_rows" U32, rd "r_exp" U32, rd "r_rwt" F16,
                    rd "branch" F32, wr "rt_tgt" F32
                ],
                128,
                flat,
            ),
            cross: g(
                "boep_tcross_hf",
                sl![rd "a" F16, rd "b" F32, rw "c" F32],
                128,
                t2w,
            ),
            gemm: g(
                "boep_tgemm_ff",
                sl![rd "a" F32, rd "b" F32, wr "c" F32],
                128,
                t2w,
            ),
            t_cross: g(
                "boep_tcross_hh",
                sl![rd "a" F16, rd "b" F16, rw "c" F32],
                128,
                t2(64),
            ),
            rdg: g(
                "boep_rdown_grad_h16",
                sl![
                    rd "r_act" F16, rd "r_off" U32, rd "r_load" U32, rd "r_tok" U32,
                    rd "r_wt" F16, rd "delta" F16, rw "acc_rd" F32
                ],
                128,
                t3,
            ),
            rxz: g(
                "boep_rxz",
                sl![
                    rd "x_ro" F16, rd "r_act" F16, rd "r_off" U32, rd "r_load" U32,
                    rd "r_tok" U32, rw "batch" F32, rw "load_tot" U32
                ],
                128,
                t3,
            ),
            rxz_ema: g(
                "boep_rxz_ema",
                sl![rd "batch" F32, rd "load_tot" U32, rw "ema" F32, rw "seen" U32],
                256,
                flat,
            ),
            rbs: g(
                "boep_rb_solve",
                sl![rd "inv_ro" F32, rd "ema" F32, wr "b_out" F32],
                128,
                GridKind::Tile3D { bx: 64, by: 64 },
            ),
            rpull: g(
                "boep_rpull_dir",
                sl![
                    rd "delta" F32, rd "b_op" F32, rd "r_off" U32, rd "r_load" U32,
                    rd "r_tok" U32, rd "r_wt" F16, wr "r_act_tgt" F32
                ],
                128,
                t3r,
            ),
            rcell: g(
                "boep_rcell_h16",
                sl![
                    rd "r_pre_gu" F16, rd "r_act" F16, rd "r_act_tgt" F32, rd "r_off" U32,
                    rd "r_load" U32, wr "r_gu_tgt" F16
                ],
                256,
                GridKind::Tile2D { bx: 16, by: 1 },
            ),
            rgug: g(
                "boep_rgu_grad",
                sl![
                    rd "x_moe" F16, rd "r_gu_tgt" F32, rd "r_off" U32, rd "r_load" U32,
                    rd "r_tok" U32, rw "acc_rgu" F32
                ],
                128,
                t3,
            ),
        }
    }
}

impl Default for RoutedContracts {
    fn default() -> Self {
        Self::new()
    }
}
