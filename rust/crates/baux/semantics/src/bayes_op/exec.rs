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
    flags: [bool; 3],
) -> Result<[bool; 3], E::Err> {
    let [inited, orth_inited, core_inited] = flags;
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
    Ok([true, next_orth, next_core])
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

/// Default block size `r` for dense (`32`) and routed (`32`) `[GR15]`/`[Li24]`
/// Dual Block Kaczmarz & Kalman updates (`LogCov.kacz_dual_proj`,
/// `kalman_proj`, `kalman_contract`) fitting 100% in single-TG SRAM (`16 KB`).
pub const DUAL_DENSE: u32 = 32;
pub const DUAL_ROUTED: u32 = 32;
/// Default SRAM `[Li24]` step budget on the `r x r` dual Gram matrix (early
/// exits at `rms <= 1e-4`; `LogCov.lie_below` guarantees `0 < K ⪯ (G_r + eps
/// I)^{-1}` and monotone contraction for every step count `k >= 1`).
pub const DUAL_STEPS: u32 = 20;
/// Default relative ridge for `r x r` Dual Block Kaczmarz Gram inversion
/// (`G_r + DUAL_RIDGE * mean_diag * I_r`).
pub const DUAL_RIDGE: f32 = 1.0e-4;

/// Shape-derived Dual Block Kaczmarz block count over `m_dim` inputs and `rows`
/// forward samples with block height `block_rows`: sweeps `6 * m_dim` total
/// rows during cold start (`e^{-6} < 0.0025` residual energy, bounded per step
/// to `2 * (rows / r)` blocks) and `ceil(m_dim / (8 * r))` (at least `2`)
/// disjoint blocks in steady state so `B` tracks moving `W` at a
/// width-invariant contraction rate.
#[must_use]
pub const fn kacz_blocks(m_dim: u32, rows: u32, block_rows: u32, seen_rows: u32) -> u32 {
    let r = if block_rows == 0 { 1 } else { block_rows };
    let max_blk = {
        let q = rows / r;
        if q == 0 { 1 } else { q }
    };
    let cold_tgt = m_dim.saturating_mul(6);
    if seen_rows < cold_tgt {
        let need = (cold_tgt - seen_rows).div_ceil(r);
        let cap = max_blk.saturating_mul(2);
        let clamped = if need > cap { cap } else { need };
        if clamped == 0 { 1 } else { clamped }
    } else {
        let denom = r.saturating_mul(8);
        let w = m_dim.div_ceil(if denom == 0 { 1 } else { denom });
        let want = if w < 2 { 2 } else { w };
        let clamped = if want > max_blk { max_blk } else { want };
        if clamped == 0 { 1 } else { clamped }
    }
}

/// Borrowed scratch buffers for `[GR15]`/`[Li24]` Dual Block Kaczmarz on an
/// `r`-row token block `[batch, r, m]` -> `[batch, r, n]`. Zero `m x m` matrix,
/// zero `SpdWhitener`, zero Cholesky, zero `db_nm` copy buffer (updates `B`
/// in-place via `bgemm_tn_acc`).
pub struct KaczBlockScratchRefs<'a, B> {
    pub x_sub: &'a B,
    pub y_sub: &'a B,
    pub u_sub: &'a B,
    pub z_rn: &'a B,
    pub g_rr: &'a B,
    pub q_rr: &'a B,
    pub k_inv: &'a B,
    pub spd_r: SpdScratchRefs<'a, B>,
}

/// Encodes one zero-Cholesky `[GR15]`/`[Li24]` Dual Block Kaczmarz update on an
/// `r`-row token block (`x_sub [batch, r, m]`, `y_sub [batch, r, n]`):
/// 1. `U = X_sub B^T`, `R = Y_sub - U`
/// 2. `G_r = X_sub X_sub^T` (`[batch, r, r]`)
/// 3. `K = Q^T Q ⪯ (G_r + eps * mean_diag * I_r)^{-1}` via cold `[Li24]`
///    `spd_warm` (`LogCov.lie_below`)
/// 4. `Z = K R`, `B += Z^T X_sub` via fused `bgemm_tn_acc`
///    (`LogCov.kacz_dual_proj`, `LogCov.kacz_dual_contract`).
///
/// Zero-padded rows (for routed experts with `load < r`) contribute zero to
/// `R`, `Z`, and `dB`, keeping empty/low-load experts exact and NaN-free.
#[allow(clippy::too_many_arguments)]
pub fn kacz_dual<E: LinearExec>(
    exec: &E,
    ctx: &mut E::Ctx<'_>,
    b_mat: &E::Buf,
    work: &KaczBlockScratchRefs<'_, E::Buf>,
    m_dim: u32,
    n_dim: u32,
    block_rows: u32,
    batch: u32,
    eps: f32,
    li_steps: u32,
) -> Result<(), E::Err> {
    exec.bgemm_nt(
        ctx,
        work.x_sub,
        b_mat,
        work.u_sub,
        [block_rows, n_dim, m_dim, batch],
    )?;
    exec.axpby(
        ctx,
        work.y_sub,
        work.u_sub,
        work.z_rn,
        batch * block_rows,
        n_dim,
        1.0,
        -1.0,
        false,
    )?;
    exec.bgemm_nt(
        ctx,
        work.x_sub,
        work.x_sub,
        work.g_rr,
        [block_rows, block_rows, m_dim, batch],
    )?;
    if block_rows <= 32 {
        exec.spd_tiny(
            ctx,
            work.g_rr,
            work.q_rr,
            work.k_inv,
            block_rows,
            batch,
            li_steps.max(1),
            eps,
            1.0e-4,
        )?;
    } else {
        let _ = spd_warm(
            exec,
            ctx,
            work.q_rr,
            work.g_rr,
            Some(work.k_inv),
            &work.spd_r,
            block_rows,
            batch,
            eps,
            li_steps.max(1),
            false,
        )?;
    }
    exec.bgemm_nn(
        ctx,
        work.k_inv,
        work.z_rn,
        work.u_sub,
        [block_rows, n_dim, block_rows, batch],
    )?;
    exec.bgemm_tna(
        ctx,
        work.u_sub,
        work.x_sub,
        b_mat,
        [n_dim, m_dim, block_rows, batch],
    )
}

/// Encodes one zero-Cholesky `P`-whitened Kalman/Kaczmarz update
/// (`LogCov.kalman_proj`, `LogCov.kalman_contract`, `[GR15]` + `[FTU23]` +
/// `[Li24]`):
/// 1. `U = X_sub B^T`, `R = Y_sub - U`
/// 2. `X_tilde = X_sub P` via `[FTU23]` `spike_right` (`O(r * rank * m)`)
/// 3. `G_r = X_sub X_tilde^T` (`[r, r]`, condition reduced up to `589x`)
/// 4. `K = Q^T Q ⪯ (G_r + eps * mean_d * I_r)^{-1}` via 1 fused SRAM `spd_tiny`
/// 5. `Z = K R`, `B += Z^T X_tilde` via fused `bgemm_tna`.
#[allow(clippy::too_many_arguments)]
pub fn kacz_kalman<E: LinearExec>(
    exec: &E,
    ctx: &mut E::Ctx<'_>,
    b_mat: &E::Buf,
    work: &KaczBlockScratchRefs<'_, E::Buf>,
    p_st: &SpikeStateRefs<'_, E::Buf>,
    p_work: &SpikeScratchRefs<'_, E::Buf>,
    x_tilde: &E::Buf,
    m_dim: u32,
    n_dim: u32,
    block_rows: u32,
    rank: u32,
    eps: f32,
    li_steps: u32,
) -> Result<(), E::Err> {
    exec.bgemm_nt(
        ctx,
        work.x_sub,
        b_mat,
        work.u_sub,
        [block_rows, n_dim, m_dim, 1],
    )?;
    exec.axpby(
        ctx, work.y_sub, work.u_sub, work.z_rn, block_rows, n_dim, 1.0, -1.0, false,
    )?;
    spike_right(
        exec,
        ctx,
        p_st.u_mat,
        p_st.m_mat,
        p_st.tau_stats,
        p_work,
        work.x_sub,
        x_tilde,
        block_rows,
        m_dim,
        rank,
    )?;
    exec.bgemm_nt(
        ctx,
        work.x_sub,
        x_tilde,
        work.g_rr,
        [block_rows, block_rows, m_dim, 1],
    )?;
    if block_rows <= 32 {
        exec.spd_tiny(
            ctx,
            work.g_rr,
            work.q_rr,
            work.k_inv,
            block_rows,
            1,
            li_steps.max(1),
            eps,
            1.0e-4,
        )?;
    } else {
        let _ = spd_warm(
            exec,
            ctx,
            work.q_rr,
            work.g_rr,
            Some(work.k_inv),
            &work.spd_r,
            block_rows,
            1,
            eps,
            li_steps.max(1),
            false,
        )?;
    }
    exec.bgemm_nn(
        ctx,
        work.k_inv,
        work.z_rn,
        work.u_sub,
        [block_rows, n_dim, block_rows, 1],
    )?;
    exec.bgemm_tna(
        ctx,
        work.u_sub,
        x_tilde,
        b_mat,
        [n_dim, m_dim, block_rows, 1],
    )
}

/// Pure FBIP divergence / step-size backoff guard (`EnnCommit` /
/// `Reliability`), shared identically across Metal 4 and CUDA-Oxide BO-EP
/// loops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepGuard {
    pub ema_loss: f64,
    pub scale: f32,
    pub backoffs: u32,
}

impl Default for StepGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl StepGuard {
    pub const fn new() -> Self {
        Self {
            ema_loss: f64::NAN,
            scale: 1.0,
            backoffs: 0,
        }
    }

    /// Pure FBIP value transition: consumes `self`, observes `batch_loss`, and
    /// returns `(next_guard, step_scale)` where `step_scale == 0.0` skips
    /// non-finite batches, halves on true divergence spikes (`+2.5` nats or
    /// `1.50x` EMA, floored at `0.10`, while gently tracking `ema_loss` so an
    /// easy document cannot trap the guard), and recovers (`1.10x` toward
    /// `1.0`) on normal batches.
    #[must_use]
    pub fn observe(self, batch_loss: f64) -> (Self, f32) {
        if !batch_loss.is_finite() {
            let scale = (self.scale * 0.25).max(1.0e-3);
            return (
                Self {
                    ema_loss: self.ema_loss,
                    scale,
                    backoffs: self.backoffs.saturating_add(1),
                },
                0.0,
            );
        }
        if !self.ema_loss.is_finite() {
            return (
                Self {
                    ema_loss: batch_loss,
                    scale: self.scale,
                    backoffs: self.backoffs,
                },
                self.scale,
            );
        }
        let spike = batch_loss > self.ema_loss + 2.5 || batch_loss > self.ema_loss * 1.50;
        let (ema_loss, scale, backoffs) = if spike {
            (
                0.98 * self.ema_loss + 0.02 * batch_loss,
                (self.scale * 0.5).max(0.10),
                self.backoffs.saturating_add(1),
            )
        } else {
            (
                0.9 * self.ema_loss + 0.1 * batch_loss,
                (self.scale * 1.10).min(1.0),
                self.backoffs,
            )
        };
        (
            Self {
                ema_loss,
                scale,
                backoffs,
            },
            scale,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::RefCell;
    use core::convert::Infallible;

    struct CpuExec;

    impl LinearExec for CpuExec {
        type Buf = RefCell<Vec<f32>>;
        type Ctx<'a> = ();
        type Err = Infallible;

        fn bgemm_nn(
            &self,
            _ctx: &mut (),
            a: &Self::Buf,
            b: &Self::Buf,
            c: &Self::Buf,
            dims: [u32; 4],
        ) -> Result<(), Infallible> {
            let [m, n, k, batch] = dims.map(|x| x as usize);
            let (av, bv) = (a.borrow(), b.borrow());
            let mut cv = c.borrow_mut();
            for bi in 0..batch {
                let (ao, bo, co) = (bi * m * k, bi * k * n, bi * m * n);
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            acc += av[ao + i * k + kk] * bv[bo + kk * n + j];
                        }
                        cv[co + i * n + j] = acc;
                    }
                }
            }
            Ok(())
        }

        fn bgemm_nt(
            &self,
            _ctx: &mut (),
            a: &Self::Buf,
            b: &Self::Buf,
            c: &Self::Buf,
            dims: [u32; 4],
        ) -> Result<(), Infallible> {
            let [m, n, k, batch] = dims.map(|x| x as usize);
            let (av, bv) = (a.borrow(), b.borrow());
            let mut cv = c.borrow_mut();
            for bi in 0..batch {
                let (ao, bo, co) = (bi * m * k, bi * n * k, bi * m * n);
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            acc += av[ao + i * k + kk] * bv[bo + j * k + kk];
                        }
                        cv[co + i * n + j] = acc;
                    }
                }
            }
            Ok(())
        }

        fn bgemm_tn(
            &self,
            _ctx: &mut (),
            a: &Self::Buf,
            b: &Self::Buf,
            c: &Self::Buf,
            dims: [u32; 4],
        ) -> Result<(), Infallible> {
            let [m, n, k, batch] = dims.map(|x| x as usize);
            let (av, bv) = (a.borrow(), b.borrow());
            let mut cv = c.borrow_mut();
            for bi in 0..batch {
                let (ao, bo, co) = (bi * k * m, bi * k * n, bi * m * n);
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            acc += av[ao + kk * m + i] * bv[bo + kk * n + j];
                        }
                        cv[co + i * n + j] = acc;
                    }
                }
            }
            Ok(())
        }

        fn bgemm_tna(
            &self,
            _ctx: &mut (),
            a: &Self::Buf,
            b: &Self::Buf,
            c: &Self::Buf,
            dims: [u32; 4],
        ) -> Result<(), Infallible> {
            let [m, n, k, batch] = dims.map(|x| x as usize);
            let (av, bv) = (a.borrow(), b.borrow());
            let mut cv = c.borrow_mut();
            for bi in 0..batch {
                let (ao, bo, co) = (bi * k * m, bi * k * n, bi * m * n);
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = cv[co + i * n + j];
                        for kk in 0..k {
                            acc += av[ao + kk * m + i] * bv[bo + kk * n + j];
                        }
                        cv[co + i * n + j] = acc;
                    }
                }
            }
            Ok(())
        }

        fn ftu_core(
            &self,
            _ctx: &mut (),
            p_core_inv: &Self::Buf,
            tau_stats: &Self::Buf,
            m_mat: &Self::Buf,
            _scratch: &Self::Buf,
            rank: u32,
        ) -> Result<(), Infallible> {
            let r = rank as usize;
            let tau_inv = tau_stats.borrow()[0];
            let pv = p_core_inv.borrow();
            let mut mv = m_mat.borrow_mut();
            for i in 0..r {
                for j in 0..r {
                    let sym = 0.5 * (pv[i * r + j] + pv[j * r + i]);
                    mv[i * r + j] = if i == j { tau_inv } else { 0.0 } - sym;
                }
            }
            Ok(())
        }

        fn ftu_apply(
            &self,
            _ctx: &mut (),
            v_in: &Self::Buf,
            tau_stats: &Self::Buf,
            sub: &Self::Buf,
            dst: &Self::Buf,
            rows: u32,
            cols: u32,
        ) -> Result<(), Infallible> {
            let tau_inv = tau_stats.borrow()[0];
            let (vv, sv) = (v_in.borrow(), sub.borrow());
            let mut dv = dst.borrow_mut();
            for i in 0..(rows as usize * cols as usize) {
                dv[i] = tau_inv * vv[i] - sv[i];
            }
            Ok(())
        }

        fn spd_stats(
            &self,
            _ctx: &mut (),
            src: &Self::Buf,
            _row_stats: &Self::Buf,
            mat_stats: &Self::Buf,
            dim: u32,
            batch: u32,
            aux: u32,
            ridge: f32,
        ) -> Result<(), Infallible> {
            let d = dim as usize;
            let sv = src.borrow();
            let mut ms = mat_stats.borrow_mut();
            for b in 0..(batch as usize) {
                let base = b * d * d;
                let (mut tr, mut u_inf, mut sq, mut err2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for i in 0..d {
                    tr += sv[base + i * d + i].max(0.0);
                    let mut row_abs = 0.0f32;
                    for j in 0..d {
                        let v = 0.5 * (sv[base + i * d + j] + sv[base + j * d + i]);
                        row_abs += v.abs();
                        sq += v * v;
                        if aux == 1 {
                            let e = v - if i == j { 1.0 } else { 0.0 };
                            err2 += e * e;
                        }
                    }
                    u_inf = u_inf.max(row_abs);
                }
                let df = (d.max(1)) as f32;
                let o = b * 4;
                if aux == 0 {
                    let mean_d = tr / df;
                    let tau = (ridge * mean_d).max(1.0e-9);
                    let u0 = (u_inf + tau)
                        .min((sq + 2.0 * tau * tr + df * tau * tau).max(0.0).sqrt())
                        .max(1.0e-12);
                    ms[o] = tau;
                    ms[o + 1] = u0;
                    ms[o + 2] = 1.0 / u0.sqrt();
                    ms[o + 3] = mean_d;
                } else if aux == 2 {
                    let u_inv = u_inf.min(sq.max(0.0).sqrt()).max(1.0e-12);
                    let cap = if ridge > 0.0 { 1.0 / ridge } else { 1.0e34 };
                    let tau_inv = cap.min(u_inv);
                    ms[o] = tau_inv;
                    ms[o + 1] = u_inv;
                    ms[o + 2] = 1.0 / tau_inv.max(1.0e-12);
                    ms[o + 3] = tr / df;
                } else {
                    let u_frob = sq.max(0.0).sqrt();
                    let err_frob = err2.max(0.0).sqrt();
                    let u_bound = u_inf.min(u_frob.min(1.0 + err_frob));
                    ms[o] = u_bound;
                    ms[o + 1] = 0.5 / u_bound.max(1.0);
                    ms[o + 2] = err_frob / df.sqrt();
                    ms[o + 3] = err_frob;
                }
            }
            Ok(())
        }

        fn spd_apply(
            &self,
            _ctx: &mut (),
            src: &Self::Buf,
            mat_stats: &Self::Buf,
            dst: &Self::Buf,
            p_buf: &Self::Buf,
            dim: u32,
            batch: u32,
            aux: u32,
            accum: u32,
        ) -> Result<(), Infallible> {
            let d = dim as usize;
            let dd = d * d;
            if aux == 2 {
                let sv = src.borrow();
                let mut dv = dst.borrow_mut();
                for i in 0..(batch as usize * dd) {
                    dv[i] = sv[i];
                }
                return Ok(());
            }
            let (sv, ms) = (src.borrow(), mat_stats.borrow());
            let mut dv = dst.borrow_mut();
            let mut pv = if aux == 0 && accum == 0 {
                Some(p_buf.borrow_mut())
            } else {
                None
            };
            for b in 0..(batch as usize) {
                let base = b * dd;
                let o = b * 4;
                for i in 0..d {
                    for j in 0..d {
                        let v = 0.5 * (sv[base + i * d + j] + sv[base + j * d + i]);
                        let diag = i == j;
                        if aux == 0 {
                            dv[base + i * d + j] = v + if diag { ms[o] } else { 0.0 };
                            if let Some(pb) = pv.as_mut() {
                                pb[base + i * d + j] = if diag { ms[o + 2] } else { 0.0 };
                            }
                        } else {
                            let eye = if diag { 1.0 } else { 0.0 };
                            dv[base + i * d + j] = eye - ms[o + 1] * (v - eye);
                        }
                    }
                }
            }
            Ok(())
        }

        fn axpby(
            &self,
            _ctx: &mut (),
            x: &Self::Buf,
            y: &Self::Buf,
            dst: &Self::Buf,
            rows: u32,
            cols: u32,
            scale: f32,
            beta: f32,
            ident: bool,
        ) -> Result<(), Infallible> {
            let (m, n) = (rows as usize, cols as usize);
            let (xv, yv) = (x.borrow(), y.borrow());
            let mut dv = dst.borrow_mut();
            for i in 0..m {
                for j in 0..n {
                    let idx = i * n + j;
                    let base = if ident {
                        if i == j { 1.0 } else { 0.0 }
                    } else {
                        xv[idx]
                    };
                    dv[idx] = scale * base + beta * yv[idx];
                }
            }
            Ok(())
        }

        fn spd_tiny(
            &self,
            _ctx: &mut (),
            g_buf: &Self::Buf,
            q_fac: &Self::Buf,
            inv_buf: &Self::Buf,
            dim: u32,
            batch: u32,
            steps: u32,
            ridge: f32,
            tol: f32,
        ) -> Result<(), Infallible> {
            use crate::semantics::ir::{TileSchedule, cpu, ops};
            let spec = ops::spd_tiny(TileSchedule::default());
            let n = (batch * dim * dim) as usize;
            let mut bufs = vec![
                g_buf.borrow()[..n].to_vec(),
                vec![0.0f32; n],
                vec![0.0f32; n],
            ];
            cpu::eval_kernel(
                &spec,
                &[("batch", batch), ("dim", dim), ("steps", steps)],
                &[ridge, tol],
                &mut bufs,
                &[vec![], vec![], vec![]],
            )
            .expect("spd_tiny cpu eval");
            q_fac.borrow_mut()[..n].copy_from_slice(&bufs[1]);
            inv_buf.borrow_mut()[..n].copy_from_slice(&bufs[2]);
            Ok(())
        }
    }

    fn zbuf(n: usize) -> RefCell<Vec<f32>> {
        RefCell::new(vec![0.0f32; n])
    }

    fn det_val(seed: usize) -> f32 {
        let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9;
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        ((x as i64) as f64 / (i64::MAX as f64)) as f32
    }

    #[test]
    fn guard_transitions() {
        let g = StepGuard::new();
        let (g, s0) = g.observe(10.0);
        assert_eq!(s0, 1.0);
        let (g, s_doc) = g.observe(11.0);
        assert_eq!(s_doc, 1.0);
        assert_eq!(g.backoffs, 0);
        let (g, s1) = g.observe(13.5);
        assert!((s1 - 0.5).abs() < 1.0e-6);
        assert_eq!(g.backoffs, 1);
        let (g, s_rec) = g.observe(9.7);
        assert!(s_rec > s1 && s_rec <= 1.0);
        let (g, s_nan) = g.observe(f64::NAN);
        assert_eq!(s_nan, 0.0);
        assert_eq!(g.backoffs, 2);
    }

    #[test]
    fn ftu_spike() {
        let (d, r, rows) = (16usize, 4usize, 64usize);
        let ridge = 0.05f32;
        // Build spiked + flat tail activation matrix X [rows, d] (modes 0..4
        // huge, 4..16 = 1.0).
        let mut x = vec![0.0f32; rows * d];
        for t in 0..rows {
            for j in 0..d {
                let sc = match j {
                    0 => 20.0,
                    1 => 10.0,
                    2 => 5.0,
                    3 => 2.5,
                    _ => 1.0,
                };
                x[t * d + j] = sc * det_val(t * d + j + 1);
            }
        }
        let x_buf = RefCell::new(x);
        // Orthonormal spread-out initial U [d, r] with distinct support across
        // spike coordinates `0..r` (interleaved modulo `r`).
        let mut u0 = vec![0.0f32; d * r];
        let norm_u = 1.0f32 / ((d / r) as f32).sqrt();
        for i in 0..d {
            u0[i * r + (i % r)] = norm_u;
        }
        let u_mat = RefCell::new(u0);
        let (c_mat, m_mat, q_orth, q_core, p_core_inv, tau_stats) = (
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * r),
            zbuf(4),
        );
        let (proj_tr, y_dr, uc_dr, z_dr, g_rr, c_lam, tmp_rn, tmp_rn2, tmp_dn) = (
            zbuf(rows * r),
            zbuf(d * r),
            zbuf(d * r),
            zbuf(d * r),
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * d),
            zbuf(r * d),
            zbuf(d * d),
        );
        let (s_mat, tmp, a_mat, m_spd, row_stats, mat_stats) = (
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * 4),
            zbuf(4),
        );
        let st = SpikeStateRefs {
            u_mat: &u_mat,
            c_mat: &c_mat,
            m_mat: &m_mat,
            q_orth: &q_orth,
            q_core: &q_core,
            p_core_inv: &p_core_inv,
            tau_stats: &tau_stats,
        };
        let work = SpikeScratchRefs {
            proj_tr: &proj_tr,
            y_dr: &y_dr,
            uc_dr: &uc_dr,
            z_dr: &z_dr,
            g_rr: &g_rr,
            c_lam: &c_lam,
            tmp_rn: &tmp_rn,
            tmp_rn2: &tmp_rn2,
            tmp_dn: &tmp_dn,
            spd_r: SpdScratchRefs {
                s_mat: &s_mat,
                tmp: &tmp,
                a_mat: &a_mat,
                m_mat: &m_spd,
                row_stats: &row_stats,
                mat_stats: &mat_stats,
            },
        };
        let mut flags = [false, false, false];
        for _ in 0..12 {
            flags = spike_warm(
                &CpuExec,
                &mut (),
                &st,
                &work,
                &x_buf,
                d as u32,
                r as u32,
                rows as u32,
                0.0,
                ridge,
                flags,
            )
            .unwrap();
        }
        let tau_inv = tau_stats.borrow()[0];
        // FTU floor strictly tighter than unfloored 1/ridge = 20.0 (no 20x tail
        // blowup!).
        assert!(tau_inv > 0.0 && tau_inv < 1.0 / ridge, "tau_inv={tau_inv}");
        // Verify left & right apply produce symmetric SPD inverse and shrink
        // spiked mode >> tail.
        let mut eye = vec![0.0f32; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }
        let eye_buf = RefCell::new(eye);
        let (out_l, out_r) = (zbuf(d * d), zbuf(d * d));
        spike_apply(
            &CpuExec,
            &mut (),
            &u_mat,
            &m_mat,
            &tau_stats,
            &work,
            &eye_buf,
            &out_l,
            d as u32,
            r as u32,
            d as u32,
        )
        .unwrap();
        spike_right(
            &CpuExec,
            &mut (),
            &u_mat,
            &m_mat,
            &tau_stats,
            &work,
            &eye_buf,
            &out_r,
            d as u32,
            d as u32,
            r as u32,
        )
        .unwrap();
        let (pl, pr) = (out_l.borrow(), out_r.borrow());
        let max_sym = (0..d * d)
            .map(|i| (pl[i] - pr[i]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_sym < 1.0e-5, "left/right mismatch={max_sym}");
        // Spiked mode 0 inverse << tail mode 15 inverse <= tau_inv < 1/ridge.
        assert!(pl[0] > 0.0 && pl[0] < 0.05 * pl[d * d - 1]);
        assert!(pl[d * d - 1] <= tau_inv + 1.0e-5);
    }

    #[test]
    fn kacz_block() {
        let (batch, m, n, r) = (2usize, 16usize, 8usize, 6usize);
        let mut w_true = vec![0.0f32; batch * n * m];
        for i in 0..w_true.len() {
            w_true[i] = det_val(i + 77);
        }
        let b_mat = zbuf(batch * n * m);
        let (x_sub, y_sub, u_sub, z_rn, g_rr, q_rr, k_inv) = (
            zbuf(batch * r * m),
            zbuf(batch * r * n),
            zbuf(batch * r * n),
            zbuf(batch * r * n),
            zbuf(batch * r * r),
            zbuf(batch * r * r),
            zbuf(batch * r * r),
        );
        let (s_mat, tmp, a_mat, m_spd, row_stats, mat_stats) = (
            zbuf(batch * r * r),
            zbuf(batch * r * r),
            zbuf(batch * r * r),
            zbuf(batch * r * r),
            zbuf(batch * r * 4),
            zbuf(batch * 4),
        );
        let work = KaczBlockScratchRefs {
            x_sub: &x_sub,
            y_sub: &y_sub,
            u_sub: &u_sub,
            z_rn: &z_rn,
            g_rr: &g_rr,
            q_rr: &q_rr,
            k_inv: &k_inv,
            spd_r: SpdScratchRefs {
                s_mat: &s_mat,
                tmp: &tmp,
                a_mat: &a_mat,
                m_mat: &m_spd,
                row_stats: &row_stats,
                mat_stats: &mat_stats,
            },
        };
        let err_norm = |b_idx: usize| -> f32 {
            let bv = b_mat.borrow();
            let off = b_idx * n * m;
            (0..n * m)
                .map(|i| {
                    let d = bv[off + i] - w_true[off + i];
                    d * d
                })
                .sum::<f32>()
                .sqrt()
        };
        let mut prev0 = err_norm(0);
        let mut prev1 = err_norm(1);
        for step in 0..48usize {
            {
                let mut xv = x_sub.borrow_mut();
                let mut yv = y_sub.borrow_mut();
                xv.fill(0.0);
                yv.fill(0.0);
                // Expert 0: full r=6 spiked block; Expert 1: partial load=4 (2
                // zero-padded rows) on normal steps and load=0 (empty expert!)
                // on step 5.
                let loads = [r, if step == 5 { 0 } else { 4 }];
                for (bi, &load) in loads.iter().enumerate() {
                    for row in 0..load {
                        for j in 0..m {
                            let sp = if j < 2 { 15.0 } else { 1.0 };
                            xv[(bi * r + row) * m + j] =
                                sp * det_val(step * 1009 + bi * 211 + row * m + j + 3);
                        }
                        for c in 0..n {
                            let mut acc = 0.0f32;
                            for j in 0..m {
                                acc += xv[(bi * r + row) * m + j] * w_true[(bi * n + c) * m + j];
                            }
                            yv[(bi * r + row) * n + c] = acc;
                        }
                    }
                }
            }
            kacz_dual(
                &CpuExec,
                &mut (),
                &b_mat,
                &work,
                m as u32,
                n as u32,
                r as u32,
                batch as u32,
                1.0e-4,
                DUAL_STEPS,
            )
            .unwrap();
            let cur0 = err_norm(0);
            let cur1 = err_norm(1);
            // Monotone non-overshooting Frobenius contraction
            // (`LogCov.kacz_dual_contract`)!
            assert!(
                cur0 <= prev0 + 1.0e-5,
                "expert 0 expanded: {cur0} > {prev0}"
            );
            assert!(
                cur1 <= prev1 + 1.0e-5,
                "expert 1 expanded: {cur1} > {prev1}"
            );
            if step == 5 {
                assert!((cur1 - prev1).abs() < 1.0e-6, "empty expert drifted!");
            }
            prev0 = cur0;
            prev1 = cur1;
        }
        let w_norm = w_true[..n * m].iter().map(|v| v * v).sum::<f32>().sqrt();
        let w_norm1 = w_true[n * m..].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            prev0 / w_norm < 5.0e-3,
            "dense spiked block did not converge: {}",
            prev0 / w_norm
        );
        assert!(
            prev1 / w_norm1 < 2.0e-2,
            "zero-padded routed block did not converge: {}",
            prev1 / w_norm1
        );
    }

    #[test]
    fn kalman_block() {
        let (m, n, r, rank) = (16usize, 8usize, 6usize, 4usize);
        let mut w_true = vec![0.0f32; n * m];
        for i in 0..w_true.len() {
            w_true[i] = det_val(i + 131);
        }
        let b_mat = zbuf(n * m);
        let (x_sub, y_sub, u_sub, z_rn, g_rr, q_rr, k_inv, x_tilde) = (
            zbuf(r * m),
            zbuf(r * n),
            zbuf(r * n),
            zbuf(r * n),
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * m),
        );
        let (s_mat, tmp, a_mat, m_spd, row_stats, mat_stats) = (
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * r),
            zbuf(r * 4),
            zbuf(4),
        );
        let kwork = KaczBlockScratchRefs {
            x_sub: &x_sub,
            y_sub: &y_sub,
            u_sub: &u_sub,
            z_rn: &z_rn,
            g_rr: &g_rr,
            q_rr: &q_rr,
            k_inv: &k_inv,
            spd_r: SpdScratchRefs {
                s_mat: &s_mat,
                tmp: &tmp,
                a_mat: &a_mat,
                m_mat: &m_spd,
                row_stats: &row_stats,
                mat_stats: &mat_stats,
            },
        };
        let mut u0 = vec![0.0f32; m * rank];
        let norm_u = 1.0f32 / ((m / rank) as f32).sqrt();
        for i in 0..m {
            u0[i * rank + (i % rank)] = norm_u;
        }
        let (u_mat, c_mat, m_mat, q_orth, q_core, p_core_inv, tau_stats) = (
            RefCell::new(u0),
            zbuf(rank * rank),
            zbuf(rank * rank),
            zbuf(rank * rank),
            zbuf(rank * rank),
            zbuf(rank * rank),
            zbuf(4),
        );
        let (proj_tr, y_dr, uc_dr, z_dr, sg_rr, c_lam, tmp_rn, tmp_rn2, tmp_dn) = (
            zbuf(r * rank),
            zbuf(m * rank),
            zbuf(m * rank),
            zbuf(m * rank),
            zbuf(rank * rank),
            zbuf(rank * rank),
            zbuf(r * rank),
            zbuf(r * rank),
            zbuf(r * m),
        );
        let pst = SpikeStateRefs {
            u_mat: &u_mat,
            c_mat: &c_mat,
            m_mat: &m_mat,
            q_orth: &q_orth,
            q_core: &q_core,
            p_core_inv: &p_core_inv,
            tau_stats: &tau_stats,
        };
        let pwork = SpikeScratchRefs {
            proj_tr: &proj_tr,
            y_dr: &y_dr,
            uc_dr: &uc_dr,
            z_dr: &z_dr,
            g_rr: &sg_rr,
            c_lam: &c_lam,
            tmp_rn: &tmp_rn,
            tmp_rn2: &tmp_rn2,
            tmp_dn: &tmp_dn,
            spd_r: SpdScratchRefs {
                s_mat: &s_mat,
                tmp: &tmp,
                a_mat: &a_mat,
                m_mat: &m_spd,
                row_stats: &row_stats,
                mat_stats: &mat_stats,
            },
        };
        let mut flags = [false, false, false];
        for step in 0..32usize {
            {
                let mut xv = x_sub.borrow_mut();
                let mut yv = y_sub.borrow_mut();
                for row in 0..r {
                    for j in 0..m {
                        let sp = if j < 2 { 25.0 } else { 1.0 };
                        xv[row * m + j] = sp * det_val(step * 997 + row * m + j + 11);
                    }
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for j in 0..m {
                            acc += xv[row * m + j] * w_true[c * m + j];
                        }
                        yv[row * n + c] = acc;
                    }
                }
            }
            flags = spike_warm(
                &CpuExec,
                &mut (),
                &pst,
                &pwork,
                &x_sub,
                m as u32,
                rank as u32,
                r as u32,
                0.85,
                -0.25,
                flags,
            )
            .unwrap();
            kacz_kalman(
                &CpuExec,
                &mut (),
                &b_mat,
                &kwork,
                &pst,
                &pwork,
                &x_tilde,
                m as u32,
                n as u32,
                r as u32,
                rank as u32,
                1.0e-4,
                DUAL_STEPS,
            )
            .unwrap();
        }
        let bv = b_mat.borrow();
        let err = (0..n * m)
            .map(|i| (bv[i] - w_true[i]).powi(2))
            .sum::<f32>()
            .sqrt();
        let w_norm = w_true.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            err / w_norm < 5.0e-3,
            "kalman_block failed to converge on 25x-spiked system: rel_err={}",
            err / w_norm
        );
    }

    #[test]
    fn kacz_sched() {
        // Cold start sweeps up to min(2 * rows / r, ceil((6*m - seen) / r))
        // blocks.
        assert_eq!(kacz_blocks(512, 1024, 32, 0), 64);
        assert_eq!(kacz_blocks(512, 1024, 32, 2048), 32);
        assert_eq!(kacz_blocks(1024, 1024, 32, 0), 64);
        assert_eq!(kacz_blocks(1024, 1024, 32, 4096), 64);
        // Steady state scales proportionally with m_dim / (8 * r), floored at
        // 2.
        assert_eq!(kacz_blocks(512, 1024, 32, 3072), 2);
        assert_eq!(kacz_blocks(768, 1024, 32, 4608), 3);
        assert_eq!(kacz_blocks(1024, 1024, 32, 6144), 4);
        assert_eq!(kacz_blocks(2048, 1024, 32, 12288), 8);
        // Boundary cases: zero block_rows, rows < r, m_dim = 0.
        assert_eq!(kacz_blocks(512, 16, 32, 0), 2);
        assert_eq!(kacz_blocks(512, 64, 0, 0), 128);
        assert_eq!(kacz_blocks(0, 1024, 32, 0), 2);
    }

    #[test]
    fn kacz_deflate() {
        // Falsification test H-D1: compare standard `kacz_dual` vs exact rank-1
        // mean-spike deflation on a 90%-mean-spiked linear system matching H1b.
        let (m, n, r) = (64usize, 16usize, 16usize);
        let w_true: Vec<f32> = (0..n * m).map(|i| det_val(i + 5) * 0.15).collect();
        let mu_dir: Vec<f32> = (0..m).map(|j| det_val(j * 13 + 7) * 3.0).collect();

        let run = |deflate: bool, spiked: bool| -> f32 {
            let (b_mat, x_sub, y_sub, u_sub, z_rn, g_rr, q_rr, k_inv) = (
                zbuf(n * m),
                zbuf(r * m),
                zbuf(r * n),
                zbuf(r * n),
                zbuf(r * n),
                zbuf(r * r),
                zbuf(r * r),
                zbuf(r * r),
            );
            let (s_mat, tmp, a_mat, m_spd, row_stats, mat_stats) = (
                zbuf(r * r),
                zbuf(r * r),
                zbuf(r * r),
                zbuf(r * r),
                zbuf(r * 2),
                zbuf(4),
            );
            let kwork = KaczBlockScratchRefs {
                x_sub: &x_sub,
                y_sub: &y_sub,
                u_sub: &u_sub,
                z_rn: &z_rn,
                g_rr: &g_rr,
                q_rr: &q_rr,
                k_inv: &k_inv,
                spd_r: SpdScratchRefs {
                    s_mat: &s_mat,
                    tmp: &tmp,
                    a_mat: &a_mat,
                    m_mat: &m_spd,
                    row_stats: &row_stats,
                    mat_stats: &mat_stats,
                },
            };
            for step in 0..24usize {
                let mut xv = x_sub.borrow_mut();
                let mut yv = y_sub.borrow_mut();
                for row in 0..r {
                    for j in 0..m {
                        let base = if spiked { mu_dir[j] } else { 0.0 };
                        xv[row * m + j] = base + det_val(step * 1009 + row * m + j + 17) * 0.4;
                    }
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for j in 0..m {
                            acc += xv[row * m + j] * w_true[c * m + j];
                        }
                        yv[row * n + c] = acc;
                    }
                }
                if deflate {
                    let mut x_bar = vec![0.0f32; m];
                    let mut y_bar = vec![0.0f32; n];
                    let inv_r = 1.0f32 / r as f32;
                    for row in 0..r {
                        for j in 0..m {
                            x_bar[j] += xv[row * m + j] * inv_r;
                        }
                        for c in 0..n {
                            y_bar[c] += yv[row * n + c] * inv_r;
                        }
                    }
                    let n2: f32 = x_bar.iter().map(|v| v * v).sum();
                    if n2 > 1.0e-12 {
                        let inv_n2 = 1.0 / n2;
                        // 1. Exact rank-1 Kaczmarz projection onto x_bar
                        let mut bv = b_mat.borrow_mut();
                        for c in 0..n {
                            let mut bx = 0.0f32;
                            for j in 0..m {
                                bx += bv[c * m + j] * x_bar[j];
                            }
                            let res = (y_bar[c] - bx) * inv_n2;
                            for j in 0..m {
                                bv[c * m + j] += res * x_bar[j];
                            }
                        }
                        drop(bv);
                        // 2. Exact orthogonal deflation: (X^perp, Y^perp) satisfies Y^perp = X^perp
                        //    W^T
                        for row in 0..r {
                            let mut dot = 0.0f32;
                            for j in 0..m {
                                dot += xv[row * m + j] * x_bar[j];
                            }
                            let coeff = dot * inv_n2;
                            for j in 0..m {
                                xv[row * m + j] -= coeff * x_bar[j];
                            }
                            for c in 0..n {
                                yv[row * n + c] -= coeff * y_bar[c];
                            }
                        }
                    }
                }
                drop(xv);
                drop(yv);
                kacz_dual(
                    &CpuExec,
                    &mut (),
                    &b_mat,
                    &kwork,
                    m as u32,
                    n as u32,
                    r as u32,
                    1,
                    DUAL_RIDGE,
                    DUAL_STEPS,
                )
                .unwrap();
            }
            let bv = b_mat.borrow();
            let err = (0..n * m)
                .map(|i| (bv[i] - w_true[i]).powi(2))
                .sum::<f32>()
                .sqrt();
            let wn = w_true.iter().map(|v| v * v).sum::<f32>().sqrt();
            err / wn
        };

        let sp_plain = run(false, true);
        let sp_defl = run(true, true);
        let iso_plain = run(false, false);
        let iso_defl = run(true, false);
        assert!(
            sp_defl < sp_plain,
            "expected deflation to help spiked system: plain={sp_plain:.4e} defl={sp_defl:.4e} (iso plain={iso_plain:.4e} defl={iso_defl:.4e})"
        );
        assert!(
            iso_defl <= iso_plain * 1.15,
            "expected deflation not to hurt isotropic system: iso_plain={iso_plain:.4e} iso_defl={iso_defl:.4e} (sp plain={sp_plain:.4e} defl={sp_defl:.4e})"
        );
    }
}
