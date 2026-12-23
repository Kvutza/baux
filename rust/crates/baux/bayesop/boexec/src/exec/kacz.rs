use super::{LinearExec, SpdScratchRefs, SpikeScratchRefs, SpikeStateRefs, spd_warm, spike_right};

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
///
/// Dimensions and regularization parameters for [`kacz_kalman`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KaczDims {
    pub m_dim: u32,
    pub n_dim: u32,
    pub block_rows: u32,
    pub rank: u32,
    pub eps: f32,
    pub li_steps: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn kacz_kalman<E: LinearExec>(
    exec: &E,
    ctx: &mut E::Ctx<'_>,
    b_mat: &E::Buf,
    work: &KaczBlockScratchRefs<'_, E::Buf>,
    p_st: &SpikeStateRefs<'_, E::Buf>,
    p_work: &SpikeScratchRefs<'_, E::Buf>,
    x_tilde: &E::Buf,
    dims: KaczDims,
) -> Result<(), E::Err> {
    let KaczDims {
        m_dim,
        n_dim,
        block_rows,
        rank,
        eps,
        li_steps,
    } = dims;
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
