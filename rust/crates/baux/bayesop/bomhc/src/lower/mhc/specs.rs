use super::layout::MhcDims;
use crate::lower::{
    dense, emit, moe_ops, nat as nat_m, opt_ops, pisa as pisa_m, readout as readout_m,
};
use ::belief::belief;
use ::bodense::lower::blocks;
use ::ops::ops;
use ::uop::uop;
use ::uop::uop::{DType, KernelSpec, TileSchedule};

#[derive(Clone, Copy)]
pub(super) struct MhcDtypes {
    pub h_bf: Option<DType>,
    pub attn_dt: Option<DType>,
    pub r_bf: Option<DType>,
    pub s_bf: Option<DType>,
    pub s_gu_bf: Option<DType>,
    pub d_sact_bf: Option<DType>,
    pub m_bf: Option<DType>,
    pub a_bf: Option<DType>,
    pub st_bf: Option<DType>,
    pub moe_dbr_bf: Option<DType>,
    pub attn_dbr_bf: Option<DType>,
    pub split_gqa: bool,
    pub split_q: u32,
    pub ng_parts: Option<u32>,
}

fn bf_safe(cfg: readout_m::MhcCfg, m: u32, kr: Option<u32>, nat_dims: &[u32]) -> bool {
    let gdt = cfg.gemm_dtype;
    kr.is_none_or(|k| {
        nat_dims
            .iter()
            .all(|&n| emit::low_gemm(gdt, m, n, k, 1.0).is_some())
    })
}

impl MhcDtypes {
    pub(super) fn build(
        dm: MhcDims,
        cfg: readout_m::MhcCfg,
        sched: TileSchedule,
        cap: u32,
        pisa: pisa_m::PisaSlots,
        nat: Option<nat_m::NatSlots>,
    ) -> Self {
        let gdt = cfg.gemm_dtype;
        let use_spike = matches!(
            cfg.mode,
            opt_ops::OptMode::NystromPolar | opt_ops::OptMode::NystromLeft
        ) && cfg.kron_rank > 0;
        let kr_t = nat.map(|n| n.k_tok * n.r_blk);
        let kr_e = nat.map(|n| n.k_exp * n.r_blk);
        let r_bf = emit::low_gemm(gdt, cap, dm.d, dm.ffn, 1.0)
            .and(emit::low_gemm(gdt, cap, dm.gu, dm.d, 1.0))
            .filter(|_| bf_safe(cfg, cap, kr_e, &[dm.d, dm.ffn, dm.gu]));
        let s_bf = if !use_spike && !dm.use_kacz {
            emit::low_gemm(gdt, dm.t, dm.d, dm.ffn, 1.0)
                .and(emit::low_gemm(gdt, dm.t, dm.gu, dm.d, 1.0))
                .filter(|_| bf_safe(cfg, dm.t, kr_t, &[dm.d, dm.ffn, dm.gu]))
        } else {
            None
        };
        let a_bf = if !dm.use_kacz && !use_spike {
            emit::low_gemm(gdt, dm.t, dm.d, dm.qc, 1.0)
                .and(emit::low_gemm(gdt, dm.t, dm.d, dm.d, 1.0))
                .filter(|_| bf_safe(cfg, dm.t, kr_t, &[dm.d, dm.qc]))
        } else {
            None
        };
        let st_bf = if !use_spike {
            emit::low_gemm(gdt, dm.t, 24, dm.d4, 1.0)
                .filter(|&dt| dt == DType::Bf16)
                .filter(|_| bf_safe(cfg, dm.t, kr_t, &[24, dm.d4]))
        } else {
            None
        };
        let split_gqa = dm.qh > dm.kvh && dm.qh.is_multiple_of(dm.kvh);
        let split_q = if split_gqa
            && pisa.block_size == 64
            && pisa.q_blocks >= 64
            && (sched.use_tensorops || sched.bm >= 64)
        {
            // Scale splits with q_blocks so sink rev entries per slice stay
            // bounded (~64/T-chunk) as context grows; clamp keeps scratch sane.
            (pisa.q_blocks.div_ceil(64)).clamp(2, 32)
        } else {
            1
        };
        let ng_parts = if !sched.use_tensorops && sched.bm >= 64 {
            opt_ops::norm_parts(dm.t)
        } else {
            None
        };
        Self {
            h_bf: emit::low_gemm(gdt, dm.t, dm.s, dm.d, 1.0),
            attn_dt: gdt.filter(|dt| matches!(dt, DType::F16 | DType::Bf16)),
            r_bf,
            s_bf,
            s_gu_bf: emit::low_gemm(s_bf, dm.t, dm.gu, dm.d, 1.0),
            d_sact_bf: emit::low_gemm(s_bf, dm.t, dm.ffn, dm.d, 1.0),
            m_bf: s_bf.filter(|&dt| {
                r_bf == Some(dt)
                    && emit::low_gemm(gdt, dm.t, dm.e, dm.d, 1.0) == Some(dt)
                    && kr_t.is_none_or(|kr| emit::low_gemm(gdt, dm.t, dm.e, kr, 1.0) == Some(dt))
            }),
            a_bf,
            st_bf,
            moe_dbr_bf: (cfg.prox.is_none()
                && r_bf == Some(DType::Bf16)
                && s_bf == Some(DType::Bf16))
            .then_some(DType::Bf16),
            attn_dbr_bf: (!dm.use_kacz && a_bf == Some(DType::Bf16)).then_some(DType::Bf16),
            split_gqa,
            split_q,
            ng_parts,
        }
    }
}

fn tag_dt(dt: DType, bf: &'static str, h16: &'static str) -> &'static str {
    if dt == DType::Bf16 { bf } else { h16 }
}

pub(super) fn set_dt(
    mut s: KernelSpec,
    dt: Option<DType>,
    bf: &'static str,
    h16: &'static str,
    bufs: &[usize],
) -> KernelSpec {
    if let Some(d) = dt {
        s.name = tag_dt(d, bf, h16);
        for &idx in bufs {
            s.bufs[idx].dtype = d;
        }
    }
    s
}

pub(super) fn rms_dt(h_bf: Option<DType>) -> KernelSpec {
    let out_dt = h_bf.unwrap_or(DType::F32);
    let name = match h_bf {
        Some(d) => tag_dt(d, "rms_norm_bf16", "rms_norm_h16"),
        None => "rms_norm",
    };
    blocks::rms_spec(out_dt, name)
}

pub(super) fn qkv_specs(dt: Option<DType>) -> (KernelSpec, KernelSpec) {
    (
        set_dt(pisa_m::q_split(), dt, "q_split_bf16", "q_split_h16", &[7]),
        set_dt(
            pisa_m::kv_split(),
            dt,
            "kv_split_bf16",
            "kv_split_h16",
            &[7, 8],
        ),
    )
}

pub(super) fn slse_dt(dt: Option<DType>, sched: TileSchedule) -> KernelSpec {
    set_dt(
        ops::sparse_lse(true, sched),
        dt,
        "sparse_lse_bf16",
        "sparse_lse_h16",
        &[0, 1, 2, 5],
    )
}

pub(super) fn sbwd_dt(
    dt: Option<DType>,
    split_gqa: bool,
    split_q: u32,
    sched: TileSchedule,
) -> KernelSpec {
    let (base, bf, h16) = if split_q > 1 {
        (
            ops::sparse_sbwd(true, sched),
            "sparse_sbwd_bf16",
            "sparse_sbwd_h16",
        )
    } else if split_gqa {
        (
            ops::sparse_hbwd(true, sched),
            "sparse_hbwd_bf16",
            "sparse_hbwd_h16",
        )
    } else {
        (
            ops::sparse_bwd(true, sched),
            "sparse_bwd_bf16",
            "sparse_bwd_h16",
        )
    };
    set_dt(base, dt, bf, h16, &[0, 1, 2, 3, 6, 7, 8])
}

pub(super) fn gsum_dt(dt: Option<DType>) -> KernelSpec {
    let mut s = ops::gqa_sum();
    if let Some(d) = dt {
        s.name = tag_dt(d, "gqa_sum_bf16", "gqa_sum_h16");
        for b in &mut s.bufs {
            b.dtype = d;
        }
    }
    s
}

pub(super) fn apack_dt(attn_dt: Option<DType>, a_bf: Option<DType>) -> KernelSpec {
    if attn_dt.is_some() && a_bf == attn_dt {
        set_dt(
            dense::attn_pack(),
            attn_dt,
            "attn_pack_bfo",
            "attn_pack_h16o",
            &[0, 3],
        )
    } else {
        set_dt(
            dense::attn_pack(),
            attn_dt,
            "attn_pack_bf16",
            "attn_pack_h16",
            &[0],
        )
    }
}

pub(super) fn aunp_specs(dt: Option<DType>) -> (KernelSpec, KernelSpec) {
    (
        set_dt(
            dense::attn_unpack(),
            dt,
            "attn_unpack_bf16",
            "attn_unpack_h16",
            &[3],
        ),
        set_dt(
            ops::flash_dot(),
            dt,
            "flash_dot_bf16",
            "flash_dot_h16",
            &[0, 1],
        ),
    )
}

pub(super) fn djoin_dt(attn_dt: Option<DType>, a_bf: Option<DType>) -> KernelSpec {
    if attn_dt.is_some() && a_bf == attn_dt {
        set_dt(
            dense::dqkv_join(),
            attn_dt,
            "dqkv_join_bfo",
            "dqkv_join_h16o",
            &[0, 1, 2, 10],
        )
    } else {
        set_dt(
            dense::dqkv_join(),
            attn_dt,
            "dqkv_join_bf16",
            "dqkv_join_h16",
            &[0, 1, 2],
        )
    }
}

pub(super) fn tgath_dt(in_bf: Option<DType>, out_bf: Option<DType>) -> KernelSpec {
    if let Some(dt) = out_bf {
        if in_bf == Some(dt) {
            return set_dt(
                moe_ops::tile_gather(),
                Some(dt),
                "tile_gather_bf",
                "tile_gather_h16io",
                &[0, 3],
            );
        }
        return set_dt(
            moe_ops::tile_gather(),
            Some(dt),
            "tile_gather_bf16",
            "tile_gather_h16",
            &[3],
        );
    }
    moe_ops::tile_gather()
}

pub(super) fn swfwd_dt(out_bf: Option<DType>, in_same: bool) -> KernelSpec {
    let out_dt = out_bf.unwrap_or(DType::F32);
    let in_dt = if in_same { out_dt } else { DType::F32 };
    let name = match (out_bf, in_same) {
        (Some(d), true) => tag_dt(d, "swiglu_fwd_bf", "swiglu_fwd_h16"),
        (Some(d), false) => tag_dt(d, "swiglu_fwd_bfo", "swiglu_fwd_h16o"),
        (None, _) => "swiglu_fwd",
    };
    blocks::swfwd_spec(in_dt, out_dt, name)
}

pub(super) fn swanal_dt(out_bf: Option<DType>, in_same: bool) -> KernelSpec {
    let out_dt = out_bf.unwrap_or(DType::F32);
    let in_dt = if in_same { out_dt } else { DType::F32 };
    let name = match (out_bf, in_same) {
        (Some(d), true) => tag_dt(d, "swbwd_bf", "swbwd_h16"),
        (Some(d), false) => tag_dt(d, "swbwd_bfo", "swbwd_h16o"),
        (None, _) => "swiglu_bwd",
    };
    blocks::swbwd_spec(in_dt, in_dt, out_dt, name)
}

pub(super) fn mgath_dt(r_bf: Option<DType>) -> KernelSpec {
    set_dt(
        moe_ops::moe_gather(),
        r_bf,
        "moe_gather_bf",
        "moe_gather_h16",
        &[0, 4],
    )
}

pub(super) fn dxgath_dt(r_bf: Option<DType>) -> KernelSpec {
    set_dt(
        moe_ops::dx_gather(),
        r_bf,
        "dx_gather_bf",
        "dx_gather_h16",
        &[0, 3],
    )
}

pub(super) fn msum_dt(r_bf: Option<DType>) -> KernelSpec {
    set_dt(moe_ops::moe_sum(), r_bf, "moe_sum_bf", "moe_sum_h16", &[0])
}

pub(super) fn rdw_dt(r_bf: Option<DType>, dbr_bf: Option<DType>) -> KernelSpec {
    if r_bf.is_some() && dbr_bf == r_bf {
        set_dt(moe_ops::route_dw(), r_bf, "rdw_bfio", "rdw_h16io", &[0, 1])
    } else {
        set_dt(
            moe_ops::route_dw(),
            r_bf,
            "route_dw_bf",
            "route_dw_h16",
            &[1],
        )
    }
}

pub(super) fn cache_specs(dt: Option<DType>) -> (KernelSpec, KernelSpec) {
    (
        set_dt(
            dense::attn_pack(),
            dt,
            "attn_pack_bf16",
            "attn_pack_h16",
            &[0],
        ),
        set_dt(
            pisa_m::win_pack(),
            dt,
            "win_pack_bf",
            "win_pack_h16",
            &[1, 5],
        ),
    )
}

pub(super) fn dkv_specs(dt: Option<DType>) -> (KernelSpec, KernelSpec) {
    (
        set_dt(pisa_m::dkv_past(), dt, "dkv_past_bf", "dkv_past_h16", &[0]),
        set_dt(pisa_m::dkv_cur(), dt, "dkv_cur_bf", "dkv_cur_h16", &[0, 5]),
    )
}

pub(super) fn bmean_specs(dt: Option<DType>) -> (KernelSpec, KernelSpec) {
    (
        set_dt(
            pisa_m::blk_kmean(),
            dt,
            "blk_kmean_bf",
            "blk_kmean_h16",
            &[0],
        ),
        set_dt(
            pisa_m::blk_qmean(),
            dt,
            "blk_qmean_bf",
            "blk_qmean_h16",
            &[0],
        ),
    )
}

pub(super) fn prox_specs(kind: belief::ProxKind) -> (KernelSpec, KernelSpec) {
    let (fnm, bnm) = match kind {
        belief::ProxKind::Sign => ("prox_fwd_s", "prox_step_s"),
        belief::ProxKind::Relu => ("prox_fwd_r", "prox_step_r"),
        belief::ProxKind::Clamp => ("prox_fwd_c", "prox_step_c"),
    };
    (dense::prox_fwd(kind, fnm), belief::prox_step(kind, bnm))
}

pub(super) fn lse_specs(padded: bool, log_bf: Option<DType>) -> (KernelSpec, KernelSpec) {
    let log_dt = log_bf.unwrap_or(DType::F32);
    if padded {
        (readout_m::lse_maxp(log_dt), readout_m::lse_rowp(log_dt))
    } else {
        (
            set_dt(ops::lse_max(), log_bf, "lse_max_bf", "lse_max_h16", &[0]),
            set_dt(ops::lse_row(), log_bf, "lse_row_bf", "lse_row_h16", &[0]),
        )
    }
}

pub(super) fn nll_spec(chunked: bool, log_bf: Option<DType>) -> KernelSpec {
    let mut s = ops::nll_loss();
    if log_bf.is_none() && !chunked {
        return s;
    }
    let log_dt = log_bf.unwrap_or(DType::F32);
    s.name = match (chunked, log_dt) {
        (true, DType::Bf16) => "nll_cbf",
        (true, DType::F16) => "nll_ch16",
        (true, _) => "nll_cf32",
        (false, DType::Bf16) => "nll_bf16",
        (false, DType::F16) => "nll_h16",
        (false, _) => "nll_loss",
    };
    s.bufs[0].dtype = log_dt;
    s.bufs[2].dtype = if chunked { DType::F32 } else { DType::U32 };
    s
}

pub(super) fn smax_spec(
    padded: bool,
    ro_dt: Option<DType>,
    log_bf: Option<DType>,
    chunked: bool,
) -> (KernelSpec, bool) {
    if padded || ro_dt.is_some() || log_bf.is_some() || chunked {
        let lbl_dt = if chunked { DType::F32 } else { DType::U32 };
        let sp = readout_m::smax_del(
            log_bf.unwrap_or(uop::DType::F32),
            ro_dt.unwrap_or(uop::DType::F32),
            lbl_dt,
            padded,
        );
        (sp, padded)
    } else {
        (ops::softmax_delta(), false)
    }
}
