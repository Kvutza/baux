//! Backend-agnostic FBIP linear-algebra and credit execution engine for BO-EP.
//!
//! Expresses `[Li24]` left-Lie SPD congruence (`SpdOps`),
//! `[FTU23]`/`LogCov.wood_tail_inv` tail-floored full-rank `r`-spike Nyström
//! preconditioning (`SpikeOps`), `[GR15]`/`[Li24]` zero-Cholesky Dual Block
//! Kaczmarz (`kacz_block_step`), and `EnnCommit`/`Reliability` step-size
//! backoff (`StepGuard`) **once** over compile-time-monomorphized backend
//! interpreters (`LinearExec`), eliminating Metal-vs-CUDA host duplication with
//! zero runtime overhead and zero extra allocations.

/// Minimal linear-algebra interpreter implemented by thin Metal 4 and
/// CUDA-Oxide adapters. Monomorphizes statically to direct GPU kernel launches.
pub trait LinearExec {
    type Buf;
    type Ctx<'a>;
    type Err;

    fn bgemm_nn(
        &self,
        ctx: &mut Self::Ctx<'_>,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        dims: [u32; 4],
    ) -> Result<(), Self::Err>;

    fn bgemm_nt(
        &self,
        ctx: &mut Self::Ctx<'_>,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        dims: [u32; 4],
    ) -> Result<(), Self::Err>;

    fn bgemm_tn(
        &self,
        ctx: &mut Self::Ctx<'_>,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        dims: [u32; 4],
    ) -> Result<(), Self::Err>;

    /// Accumulating batched GEMM TN: `C[b] += A[b]^T @ B[b]` (IR `bgemm_tn_acc`
    /// on Metal 4; `accum = 1` 2x-TF32 `bgemm_tn` on CUDA).
    fn bgemm_tna(
        &self,
        ctx: &mut Self::Ctx<'_>,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        dims: [u32; 4],
    ) -> Result<(), Self::Err>;

    /// `[FTU23]` tail-floored Woodbury core (`ir::ops::ftu_core`):
    /// `m_mat = tau_stats[0] * I_r - p_core_inv`. `scratch` is a disjoint
    /// `r x r` buffer for backends whose apply kernel takes an auxiliary slot.
    #[allow(clippy::too_many_arguments)]
    fn ftu_core(
        &self,
        ctx: &mut Self::Ctx<'_>,
        p_core_inv: &Self::Buf,
        tau_stats: &Self::Buf,
        m_mat: &Self::Buf,
        scratch: &Self::Buf,
        rank: u32,
    ) -> Result<(), Self::Err>;

    /// `[FTU23]` tail-floored Woodbury combine (`ir::ops::ftu_apply`):
    /// `dst = tau_stats[0] * v_in - sub` over `[rows, cols]`.
    #[allow(clippy::too_many_arguments)]
    fn ftu_apply(
        &self,
        ctx: &mut Self::Ctx<'_>,
        v_in: &Self::Buf,
        tau_stats: &Self::Buf,
        sub: &Self::Buf,
        dst: &Self::Buf,
        rows: u32,
        cols: u32,
    ) -> Result<(), Self::Err>;

    #[allow(clippy::too_many_arguments)]
    fn spd_stats(
        &self,
        ctx: &mut Self::Ctx<'_>,
        src: &Self::Buf,
        row_stats: &Self::Buf,
        mat_stats: &Self::Buf,
        dim: u32,
        batch: u32,
        aux: u32,
        ridge: f32,
    ) -> Result<(), Self::Err>;

    #[allow(clippy::too_many_arguments)]
    fn spd_apply(
        &self,
        ctx: &mut Self::Ctx<'_>,
        src: &Self::Buf,
        mat_stats: &Self::Buf,
        dst: &Self::Buf,
        p_buf: &Self::Buf,
        dim: u32,
        batch: u32,
        aux: u32,
        accum: u32,
    ) -> Result<(), Self::Err>;

    #[allow(clippy::too_many_arguments)]
    fn axpby(
        &self,
        ctx: &mut Self::Ctx<'_>,
        x: &Self::Buf,
        y: &Self::Buf,
        dst: &Self::Buf,
        rows: u32,
        cols: u32,
        scale: f32,
        beta: f32,
        ident: bool,
    ) -> Result<(), Self::Err>;

    /// Single-TG / single-CTA fused SRAM `[Li24]` SPD whitener + inverse
    /// (`ir::ops::spd_tiny`, `dim <= 32`): writes `q_fac ≈ S^{-1/2}` and
    /// `inv = q_fac^T q_fac ⪯ (sym(g) + max(ridge * mean_d, 1e-9) * I)^{-1}`
    /// in one launch with zero DRAM roundtrips.
    #[allow(clippy::too_many_arguments)]
    fn spd_tiny(
        &self,
        ctx: &mut Self::Ctx<'_>,
        g_buf: &Self::Buf,
        q_fac: &Self::Buf,
        inv_buf: &Self::Buf,
        dim: u32,
        batch: u32,
        steps: u32,
        ridge: f32,
        tol: f32,
    ) -> Result<(), Self::Err>;
}

/// Borrowed `[Li24]` SPD congruence scratch buffers (zero allocation).
pub struct SpdScratchRefs<'a, B> {
    pub s_mat: &'a B,
    pub tmp: &'a B,
    pub a_mat: &'a B,
    pub m_mat: &'a B,
    pub row_stats: &'a B,
    pub mat_stats: &'a B,
}

/// Encodes one `[Li24]` left-Lie congruence step (3 GEMMs total):
/// `A = Q S Q^T`, `M = I - eta (sym(A) - I)`, `Q <- M Q`.
pub fn spd_step<E: LinearExec>(
    exec: &E,
    ctx: &mut E::Ctx<'_>,
    q_fac: &E::Buf,
    work: &SpdScratchRefs<'_, E::Buf>,
    dim: u32,
    batch: u32,
) -> Result<(), E::Err> {
    exec.bgemm_nn(ctx, q_fac, work.s_mat, work.tmp, [dim, dim, dim, batch])?;
    exec.bgemm_nt(ctx, work.tmp, q_fac, work.a_mat, [dim, dim, dim, batch])?;
    exec.spd_stats(
        ctx,
        work.a_mat,
        work.row_stats,
        work.mat_stats,
        dim,
        batch,
        1,
        0.0,
    )?;
    exec.spd_apply(
        ctx,
        work.a_mat,
        work.mat_stats,
        work.m_mat,
        q_fac,
        dim,
        batch,
        1,
        1,
    )?;
    exec.bgemm_nn(ctx, work.m_mat, q_fac, work.tmp, [dim, dim, dim, batch])?;
    // Bind disjoint `work.m_mat` at `p_buf` when `aux == 2` (`dst == q_fac`) to
    // prevent WAW aliasing.
    exec.spd_apply(
        ctx,
        work.tmp,
        work.mat_stats,
        q_fac,
        work.m_mat,
        dim,
        batch,
        2,
        1,
    )
}

/// Encodes zero-sync steady-state `[Li24]` warm congruence steps and optionally
/// writes `dst_inv = Q^T Q = S^{-1}`. Returns updated `inited` state (`true`).
#[allow(clippy::too_many_arguments)]
pub fn spd_warm<E: LinearExec>(
    exec: &E,
    ctx: &mut E::Ctx<'_>,
    q_fac: &E::Buf,
    g_buf: &E::Buf,
    dst_inv: Option<&E::Buf>,
    work: &SpdScratchRefs<'_, E::Buf>,
    dim: u32,
    batch: u32,
    ridge: f32,
    steps: u32,
    inited: bool,
) -> Result<bool, E::Err> {
    let accum = u32::from(inited);
    exec.spd_stats(
        ctx,
        g_buf,
        work.row_stats,
        work.mat_stats,
        dim,
        batch,
        0,
        ridge,
    )?;
    exec.spd_apply(
        ctx,
        g_buf,
        work.mat_stats,
        work.s_mat,
        q_fac,
        dim,
        batch,
        0,
        accum,
    )?;
    for _ in 0..steps.max(1) {
        spd_step(exec, ctx, q_fac, work, dim, batch)?;
    }
    if let Some(inv) = dst_inv {
        exec.bgemm_tn(ctx, q_fac, q_fac, inv, [dim, dim, dim, batch])?;
    }
    Ok(true)
}

/// Borrowed `LogCov.wood_orth_inv` full-rank `r`-spike Woodbury scratch
/// buffers.
pub struct SpikeScratchRefs<'a, B> {
    pub proj_tr: &'a B,
    pub y_dr: &'a B,
    pub uc_dr: &'a B,
    pub z_dr: &'a B,
    pub g_rr: &'a B,
    pub c_lam: &'a B,
    pub tmp_rn: &'a B,
    pub tmp_rn2: &'a B,
    pub tmp_dn: &'a B,
    pub spd_r: SpdScratchRefs<'a, B>,
}

/// Borrowed persistent buffers of a `[FTU23]` tail-floored full-rank `r`-spike
/// Nyström whitener (`LogCov.wood_tail_inv`, `LogCov.ftu_floor_bound`).
pub struct SpikeStateRefs<'a, B> {
    pub u_mat: &'a B,
    pub c_mat: &'a B,
    pub m_mat: &'a B,
    pub q_orth: &'a B,
    pub q_core: &'a B,
    pub p_core_inv: &'a B,
    pub tau_stats: &'a B,
}

/// Encodes one zero-sync steady-state `O(r T d)` streaming update for
/// `LogCov.wood_orth_inv` (`S ≈ λ I_d + U C U^T`), never forming the `d x d`
/// Gram matrix or `d x d` inverse. Returns `(inited, q_orth_inited,
/// Explicit initialization flags for [`spike_warm`] replacing unnamed `[bool;
/// 3]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarmFlags {
    pub inited: bool,
    pub orth: bool,
    pub core: bool,
}

impl WarmFlags {
    pub const NONE: Self = Self {
        inited: false,
        orth: false,
        core: false,
    };
    pub const ALL: Self = Self {
        inited: true,
        orth: true,
        core: true,
    };
}

/// q_core_inited)`.
#[allow(clippy::too_many_arguments)]
pub fn spike_warm<E: LinearExec>(
    exec: &E,
    ctx: &mut E::Ctx<'_>,
    st: &SpikeStateRefs<'_, E::Buf>,
    work: &SpikeScratchRefs<'_, E::Buf>,
    x_f32: &E::Buf,
    dim: u32,
    rank: u32,
    rows: u32,
    beta: f32,
    ridge: f32,
    flags: WarmFlags,
) -> Result<WarmFlags, E::Err> {
    let WarmFlags {
        inited,
        orth: orth_inited,
        core: core_inited,
    } = flags;
    let inv_t = 1.0f32 / rows.max(1) as f32;
    exec.bgemm_nn(ctx, x_f32, st.u_mat, work.proj_tr, [rows, rank, dim, 1])?;
    exec.bgemm_tn(ctx, x_f32, work.proj_tr, work.y_dr, [dim, rank, rows, 1])?;
    if inited && beta > 0.0 {
        exec.bgemm_nn(ctx, st.u_mat, st.c_mat, work.uc_dr, [dim, rank, rank, 1])?;
        exec.axpby(
            ctx,
            work.uc_dr,
            work.y_dr,
            work.z_dr,
            dim,
            rank,
            beta,
            (1.0 - beta) * inv_t,
            false,
        )?;
    } else {
        exec.axpby(
            ctx, work.y_dr, work.y_dr, work.z_dr, dim, rank, inv_t, 0.0, false,
        )?;
    }
    exec.bgemm_tn(ctx, work.z_dr, work.z_dr, work.g_rr, [rank, rank, dim, 1])?;
    // Cold-start `[Li24]` on tiny `r x r` `G_rr = Z^T Z` (`LogCov.lie_below`):
    // single fused SRAM `spd_tiny` dispatch when `rank <= 32` (1 launch vs
    // 140).
    let next_orth = if rank <= 32 {
        exec.spd_tiny(
            ctx, work.g_rr, st.q_orth, work.c_lam, rank, 1, 20, 1.0e-6, 1.0e-5,
        )?;
        true
    } else {
        spd_warm(
            exec,
            ctx,
            st.q_orth,
            work.g_rr,
            None,
            &work.spd_r,
            rank,
            1,
            1.0e-6,
            20,
            false,
        )?
    };
    // Stage `U_new = Z Q_orth^T` in `work.y_dr` so we can rotate the EMA core
    // `O = U_new^T U_old` before updating `st.u_mat`.
    exec.bgemm_nt(ctx, work.z_dr, st.q_orth, work.y_dr, [dim, rank, rank, 1])?;
    // Exact symmetric `[FTU23]` Rayleigh-Ritz core `C_new = U_new^T S_ema
    // U_new` (always symmetric PSD with condition `kap(S)` rather than
    // `kap(S)^2`).
    exec.bgemm_nn(ctx, x_f32, work.y_dr, work.proj_tr, [rows, rank, dim, 1])?;
    exec.bgemm_tn(
        ctx,
        work.proj_tr,
        work.proj_tr,
        work.g_rr,
        [rank, rank, rows, 1],
    )?;
    if inited && beta > 0.0 {
        exec.bgemm_tn(ctx, work.y_dr, st.u_mat, work.c_lam, [rank, rank, dim, 1])?;
        exec.bgemm_nn(
            ctx,
            work.c_lam,
            st.c_mat,
            work.spd_r.tmp,
            [rank, rank, rank, 1],
        )?;
        exec.bgemm_nt(
            ctx,
            work.spd_r.tmp,
            work.c_lam,
            work.spd_r.a_mat,
            [rank, rank, rank, 1],
        )?;
        exec.axpby(
            ctx,
            work.spd_r.a_mat,
            work.g_rr,
            st.c_mat,
            rank,
            rank,
            beta,
            (1.0 - beta) * inv_t,
            false,
        )?;
    } else {
        exec.axpby(
            ctx, work.g_rr, work.g_rr, st.c_mat, rank, rank, inv_t, 0.0, false,
        )?;
    }
    exec.axpby(
        ctx, work.y_dr, work.y_dr, st.u_mat, dim, rank, 1.0, 0.0, false,
    )?;
    // When `ridge < 0.0`, use scale-adaptive relative ridge
    // `tau = (-ridge) * tr(C) / dim` (exact scale invariance across activation
    // and gradient norms from `1e-4` to `200`). When `ridge >= 0.0`, add
    // absolute `ridge * I`.
    let (next_core, ftu_ridge) = if ridge < 0.0 && rank <= 32 {
        let rel = (-ridge) * (rank as f32 / dim.max(1) as f32);
        exec.spd_tiny(
            ctx,
            st.c_mat,
            st.q_core,
            st.p_core_inv,
            rank,
            1,
            20,
            rel,
            1.0e-5,
        )?;
        (true, 0.0)
    } else {
        let abs_r = ridge.abs();
        exec.axpby(
            ctx, st.c_mat, st.c_mat, work.c_lam, rank, rank, abs_r, 1.0, true,
        )?;
        let nc = if rank <= 32 {
            exec.spd_tiny(
                ctx,
                work.c_lam,
                st.q_core,
                st.p_core_inv,
                rank,
                1,
                20,
                0.0,
                1.0e-5,
            )?;
            true
        } else {
            spd_warm(
                exec,
                ctx,
                st.q_core,
                work.c_lam,
                Some(st.p_core_inv),
                &work.spd_r,
                rank,
                1,
                0.0,
                20,
                false,
            )?
        };
        (nc, abs_r)
    };
    let _ = (orth_inited, core_inited);
    // Exact `[FTU23]` tail floor (`LogCov.ftu_floor_bound`,
    // `LogCov.wood_tail_inv`): `tau_stats[0] = min(1 / ftu_ridge,
    // min(||P_core_inv||_inf, ||P_core_inv||_F))`, `M = tau_inv * I_r -
    // P_core_inv ⪰ 0` (zero host sync, zero eigendecomposition).
    exec.spd_stats(
        ctx,
        st.p_core_inv,
        work.spd_r.row_stats,
        st.tau_stats,
        rank,
        1,
        2,
        ftu_ridge,
    )?;
    exec.ftu_core(ctx, st.p_core_inv, st.tau_stats, st.m_mat, work.c_lam, rank)?;
    Ok(WarmFlags {
        inited: true,
        orth: next_orth,
        core: next_core,
    })
}

/// Applies exact `[FTU23]` tail-floored left inverse
/// `S^{-1} V = tau_inv * V - U (M (U^T V))` in `O(r d cols)` FLOPs with zero
/// host readback.
#[allow(clippy::too_many_arguments)]
pub fn spike_apply<E: LinearExec>(
    exec: &E,
    ctx: &mut E::Ctx<'_>,
    u_mat: &E::Buf,
    m_mat: &E::Buf,
    tau_stats: &E::Buf,
    work: &SpikeScratchRefs<'_, E::Buf>,
    v_in: &E::Buf,
    v_out: &E::Buf,
    dim: u32,
    rank: u32,
    cols: u32,
) -> Result<(), E::Err> {
    exec.bgemm_tn(ctx, u_mat, v_in, work.tmp_rn, [rank, cols, dim, 1])?;
    exec.bgemm_nn(ctx, m_mat, work.tmp_rn, work.tmp_rn2, [rank, cols, rank, 1])?;
    exec.bgemm_nn(ctx, u_mat, work.tmp_rn2, work.tmp_dn, [dim, cols, rank, 1])?;
    exec.ftu_apply(ctx, v_in, tau_stats, work.tmp_dn, v_out, dim, cols)
}

/// Applies exact `[FTU23]` tail-floored right inverse
/// `V S^{-1} = tau_inv * V - ((V U) M) U^T` in `O(r rows d)` FLOPs with zero
/// host readback.
#[allow(clippy::too_many_arguments)]
pub fn spike_right<E: LinearExec>(
    exec: &E,
    ctx: &mut E::Ctx<'_>,
    u_mat: &E::Buf,
    m_mat: &E::Buf,
    tau_stats: &E::Buf,
    work: &SpikeScratchRefs<'_, E::Buf>,
    v_in: &E::Buf,
    v_out: &E::Buf,
    rows: u32,
    dim: u32,
    rank: u32,
) -> Result<(), E::Err> {
    exec.bgemm_nn(ctx, v_in, u_mat, work.tmp_rn, [rows, rank, dim, 1])?;
    exec.bgemm_nn(ctx, work.tmp_rn, m_mat, work.tmp_rn2, [rows, rank, rank, 1])?;
    exec.bgemm_nt(ctx, work.tmp_rn2, u_mat, work.tmp_dn, [rows, dim, rank, 1])?;
    exec.ftu_apply(ctx, v_in, tau_stats, work.tmp_dn, v_out, rows, dim)
}

/// Applies exact rank-`r` normalized left inverse square root
/// (`AffinePolar.spike_exact`): `L_norm V = V - U (M_half (U^T V))` in
/// `O(r d cols)` FLOPs with `0 < L_norm ⪯ I`.
#[allow(clippy::too_many_arguments)]
pub fn half_left<E: LinearExec>(
    exec: &E,
    ctx: &mut E::Ctx<'_>,
    u_mat: &E::Buf,
    m_half: &E::Buf,
    work: &SpikeScratchRefs<'_, E::Buf>,
    v_in: &E::Buf,
    v_out: &E::Buf,
    dim: u32,
    rank: u32,
    cols: u32,
) -> Result<(), E::Err> {
    exec.bgemm_tn(ctx, u_mat, v_in, work.tmp_rn, [rank, cols, dim, 1])?;
    exec.bgemm_nn(
        ctx,
        m_half,
        work.tmp_rn,
        work.tmp_rn2,
        [rank, cols, rank, 1],
    )?;
    exec.bgemm_nn(ctx, u_mat, work.tmp_rn2, work.tmp_dn, [dim, cols, rank, 1])?;
    exec.axpby(ctx, v_in, work.tmp_dn, v_out, dim, cols, 1.0, -1.0, false)
}

/// Applies exact rank-`r` normalized right inverse square root
/// (`AffinePolar.spike_exact`): `V R_norm = V - ((V U) M_half) U^T` in
/// `O(r rows d)` FLOPs with `0 < R_norm ⪯ I`.
#[allow(clippy::too_many_arguments)]
pub fn half_right<E: LinearExec>(
    exec: &E,
    ctx: &mut E::Ctx<'_>,
    u_mat: &E::Buf,
    m_half: &E::Buf,
    work: &SpikeScratchRefs<'_, E::Buf>,
    v_in: &E::Buf,
    v_out: &E::Buf,
    rows: u32,
    dim: u32,
    rank: u32,
) -> Result<(), E::Err> {
    exec.bgemm_nn(ctx, v_in, u_mat, work.tmp_rn, [rows, rank, dim, 1])?;
    exec.bgemm_nn(
        ctx,
        work.tmp_rn,
        m_half,
        work.tmp_rn2,
        [rows, rank, rank, 1],
    )?;
    exec.bgemm_nt(ctx, work.tmp_rn2, u_mat, work.tmp_dn, [rows, dim, rank, 1])?;
    exec.axpby(ctx, v_in, work.tmp_dn, v_out, rows, dim, 1.0, -1.0, false)
}

mod kacz;
#[cfg(test)]
mod tests;

pub use kacz::{
    DUAL_DENSE, DUAL_RIDGE, DUAL_ROUTED, DUAL_STEPS, KaczBlockScratchRefs, KaczDims, StepGuard,
    kacz_blocks, kacz_dual, kacz_kalman,
};
