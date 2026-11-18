//! Pure functional (`no_std`-compatible) mathematical core and reference oracle
//! for Bayesian Operator Expectation Propagation (BO-EP).
//!
//! Grounded 1-to-1 in Lean 4 kernel-verified theorems:
//! - `BauxResearch.Optimization.BayesOp`: input-output coupling barrier,
//!   subsampled Bayesian operator identification (`op_exact`, `op_ridge`,
//!   `op_align`, `op_drift`), conditional quantile-cell nonlinear inversion
//!   (`cell_id`, `cell_err`, `cell_unblind`, `cell_gen`), residual depth
//!   stability (`res_bound`), Pólya-Gamma readout precision (`nat_step`,
//!   `nat_pos`, `nat_bal`), and reverse-chunk compact cross-chunk credit
//!   (`chunk_exact`, `chunk_fact`).
//! - `BauxResearch.Optimization.KronScreen`: two-sided `GL(d) x GL(d)` Bayesian
//!   precision conditioning (`kron_inv`, `stream_pd`, `head_damp`; Kim et al.,
//!   arXiv:2603.26554, 2026).
//! - `BauxResearch.Optimization.LogCov`: `O(log n)`-depth full-rank dyadic
//!   Givens butterfly precision (`tree_orth`, `tree_elim`, `tree_spike`).
//! - Polson, Scott, & Windle (2013), JASA 108(504):1339-1349.

use alloc::vec;
use alloc::vec::Vec;

#[path = "bayes_op/cell.rs"]
mod cell;
#[path = "bayes_op/charts.rs"]
pub mod charts;
#[cfg(all(
    not(feature = "cuda-host"),
    not(feature = "cuda-device"),
    not(target_arch = "nvptx64")
))]
#[path = "bayes_op/coord.rs"]
pub mod coord;
#[path = "bayes_op/credit.rs"]
mod credit;
#[path = "bayes_op/exec.rs"]
pub mod exec;
#[path = "bayes_op/lower.rs"]
pub mod lower;
#[path = "bayes_op/model.rs"]
pub mod model;
#[path = "bayes_op/protocol.rs"]
pub mod protocol;

pub use cell::{cell_gate2d, cell_slope1d};
pub use charts::ChartSpec;
#[cfg(all(
    not(feature = "cuda-host"),
    not(feature = "cuda-device"),
    not(target_arch = "nvptx64")
))]
pub use coord::{BoepCoord, COORD_DIM, CoordBounds, POOL_SIZE};
pub use credit::{TreeRot, chunk_credit};
pub use exec::{
    DUAL_DENSE, DUAL_RIDGE, DUAL_ROUTED, DUAL_STEPS, KaczBlockScratchRefs, LinearExec,
    SpdScratchRefs, SpikeScratchRefs, SpikeStateRefs, StepGuard, kacz_blocks, kacz_dual,
    kacz_kalman, spd_step, spd_warm, spike_apply, spike_right, spike_warm,
};
pub use lower::{
    AttnTables, EvalPlan, HeadSlots, LinSlots, Lowered, Metrics, NormSlots, OptMode, ProxCfg,
    ProxPlan, ProxShape, ProxSlots, PullMode, StepPlan, StepShape, StepSlots, TensorEntry,
    TrainCfg, TrainPlan, TrainSlots, WeightStats, canonical_train, lower_boep, lower_eval,
    lower_graph, lower_model, lower_muon, lower_prox, lower_train,
};
pub use model::{
    BlockOp, GraphSpec, HeadKind, LinearSpec, MemoryBudget, ModelConfig, PisaTree, RmsSpec,
    YarnConfig,
};
pub use protocol::{
    BoepConfig, ChainedSpec, LrSchedule, RunReport, StageTimings, TokenCsr, Transport,
    schedule_eta, step_eta, to_bpb,
};

/// Typed hyperparameters for Bayesian Operator Expectation Propagation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpSpec {
    pub ridge: f64,
    pub forgetting: f64,
    pub ns_iters: usize,
    pub cells: usize,
    pub cell_ridge: f64,
    pub step_rate: f64,
    pub decay: f64,
}

impl Default for OpSpec {
    fn default() -> Self {
        Self {
            ridge: 1.0e-3,
            forgetting: 0.9,
            ns_iters: 12,
            cells: 8,
            cell_ridge: 1.0e-4,
            step_rate: 0.05,
            decay: 1.0e-4,
        }
    }
}

/// Matrix product `A[m, k] @ B[k, n]` in row-major order.
#[must_use]
pub fn mat_mul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        let a_row = i * k;
        let o_row = i * n;
        for p in 0..k {
            let av = a[a_row + p];
            if av == 0.0 {
                continue;
            }
            let b_row = p * n;
            for j in 0..n {
                out[o_row + j] += av * b[b_row + j];
            }
        }
    }
    out
}

/// Matrix product `A[m, t] @ B^T[t, n]` (`A` is `m x t`, `B` is `n x t`).
#[must_use]
pub fn mat_trans(a: &[f64], b: &[f64], m: usize, t: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        let a_row = i * t;
        let o_row = i * n;
        for j in 0..n {
            let b_row = j * t;
            let mut acc = 0.0;
            for s in 0..t {
                acc += a[a_row + s] * b[b_row + s];
            }
            out[o_row + j] = acc;
        }
    }
    out
}

/// Frobenius-initialized Newton-Schulz inverse of a symmetric PD `d x d` matrix
/// (`WakeFlow.frob_bound`, `WakeFlow.ns_err`).
#[must_use]
pub fn ns_invert(a: &[f64], d: usize, iters: usize) -> Vec<f64> {
    let frob_sq: f64 = a.iter().map(|&v| v * v).sum();
    let inv_frob = if frob_sq > 1.0e-30 {
        1.0 / frob_sq.sqrt()
    } else {
        0.0
    };
    let mut y = vec![0.0; d * d];
    for i in 0..d {
        y[i * d + i] = inv_frob;
    }
    for _ in 0..iters {
        let ay = mat_mul(a, &y, d, d, d);
        let mut two_minus = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let idx = i * d + j;
                two_minus[idx] = if i == j { 2.0 - ay[idx] } else { -ay[idx] };
            }
        }
        y = mat_mul(&y, &two_minus, d, d, d);
    }
    y
}

fn ridge_scale(gram: &[f64], d: usize, rel_ridge: f64) -> f64 {
    let mut trace = 0.0;
    for i in 0..d {
        let v = gram[i * d + i];
        if v > 0.0 {
            trace += v;
        }
    }
    let mean_diag = (trace / (d.max(1) as f64)).max(1.0e-12);
    (rel_ridge * mean_diag).max(1.0e-12)
}

fn add_ridge(gram: &[f64], d: usize, lam: f64) -> Vec<f64> {
    let mut out = gram.to_vec();
    for i in 0..d {
        out[i * d + i] += lam;
    }
    out
}

/// Streaming sufficient statistics for one linear operator `Y = W X`
/// (`W: out_dim x in_dim`, `X: in_dim x T`, `Y: out_dim x T`).
#[derive(Clone, Debug, PartialEq)]
pub struct OpState {
    pub out_dim: usize,
    pub in_dim: usize,
    pub gram_x: Vec<f64>,
    pub cross_xy: Vec<f64>,
    pub gram_r: Vec<f64>,
    pub steps: u64,
}

impl OpState {
    /// Initializes zero sufficient statistics for an `out_dim x in_dim`
    /// operator.
    #[must_use]
    pub fn new(out_dim: usize, in_dim: usize) -> Self {
        Self {
            out_dim,
            in_dim,
            gram_x: vec![0.0; in_dim * in_dim],
            cross_xy: vec![0.0; in_dim * out_dim],
            gram_r: vec![0.0; out_dim * out_dim],
            steps: 0,
        }
    }

    /// Subsampled Bayesian operator identification (`BayesOp.op_exact`,
    /// `op_ridge`, `op_align`, `op_drift`): updates streaming `(G_x, C_xy)`
    /// from forward pairs `(X, Y)` and returns `(next_state, w_dual)` where
    /// `w_dual = (G_x + lam I)^{-1} C_xy` (`in_dim x out_dim`) recovers `W^T`
    /// without reading `W` or taking derivatives.
    #[must_use]
    pub fn observe(self, x: &[f64], y: &[f64], tokens: usize, spec: OpSpec) -> (Self, Vec<f64>) {
        let n = self.in_dim;
        let m = self.out_dim;
        let t_id = tokens.min(2 * n.max(1)).max(1).min(tokens);
        let rho = if self.steps == 0 {
            0.0
        } else {
            spec.forgetting
        };
        let inv_t = 1.0 / (t_id.max(1) as f64);

        let mut gx = vec![0.0; n * n];
        let mut cxy = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for s in 0..t_id {
                    acc += x[i * tokens + s] * x[j * tokens + s];
                }
                let idx = i * n + j;
                gx[idx] = rho * self.gram_x[idx] + inv_t * acc;
            }
            for j in 0..m {
                let mut acc = 0.0;
                for s in 0..t_id {
                    acc += x[i * tokens + s] * y[j * tokens + s];
                }
                let idx = i * m + j;
                cxy[idx] = rho * self.cross_xy[idx] + inv_t * acc;
            }
        }
        let lam = ridge_scale(&gx, n, spec.ridge);
        let sx = add_ridge(&gx, n, lam);
        let sx_inv = ns_invert(&sx, n, spec.ns_iters);
        let w_dual = mat_mul(&sx_inv, &cxy, n, n, m);
        let next = Self {
            out_dim: m,
            in_dim: n,
            gram_x: gx,
            cross_xy: cxy,
            gram_r: self.gram_r,
            steps: self.steps + 1,
        };
        (next, w_dual)
    }

    /// Propagates downstream target residuals `R_out` (`out_dim x tokens`) to
    /// `R_in = W_dual @ R_out` (`in_dim x tokens`).
    #[must_use]
    pub fn pullback(
        w_dual: &[f64],
        residual: &[f64],
        out_dim: usize,
        in_dim: usize,
        tokens: usize,
    ) -> Vec<f64> {
        mat_mul(w_dual, residual, in_dim, out_dim, tokens)
    }

    /// Exact two-sided `GL(out_dim) x GL(in_dim)` Bayesian precision update
    /// (`KronScreen.kron_inv`, `stream_pd`, `head_damp`):
    /// `delta_w = S_r^{-1} ((1/T) R X^T) S_x^{-1}` (`out_dim x in_dim`).
    #[must_use]
    pub fn kron_step(
        self,
        x: &[f64],
        residual: &[f64],
        tokens: usize,
        spec: OpSpec,
    ) -> (Self, Vec<f64>) {
        let n = self.in_dim;
        let m = self.out_dim;
        let rho = if self.steps <= 1 {
            0.0
        } else {
            spec.forgetting
        };
        let inv_t = 1.0 / (tokens.max(1) as f64);

        let mut gr = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                let mut acc = 0.0;
                for s in 0..tokens {
                    acc += residual[i * tokens + s] * residual[j * tokens + s];
                }
                let idx = i * m + j;
                gr[idx] = rho * self.gram_r[idx] + inv_t * acc;
            }
        }

        let mut raw = mat_trans(residual, x, m, tokens, n);
        for v in &mut raw {
            *v *= inv_t;
        }

        let lam_x = ridge_scale(&self.gram_x, n, spec.ridge);
        let lam_r = ridge_scale(&gr, m, spec.ridge);
        let sx_inv = ns_invert(&add_ridge(&self.gram_x, n, lam_x), n, spec.ns_iters);
        let sr_inv = ns_invert(&add_ridge(&gr, m, lam_r), m, spec.ns_iters);

        let left = mat_mul(&sr_inv, &raw, m, m, n);
        let delta_w = mat_mul(&left, &sx_inv, m, n, n);
        let next = Self {
            out_dim: m,
            in_dim: n,
            gram_x: self.gram_x,
            cross_xy: self.cross_xy,
            gram_r: gr,
            steps: self.steps,
        };
        (next, delta_w)
    }
}

/// Overflow-safe logistic sigmoid `sigma(psi) = (1 + exp(-psi))^-1`.
#[must_use]
pub fn sigm(psi: f64) -> f64 {
    if psi >= 0.0 {
        1.0 / (1.0 + (-psi).exp())
    } else {
        let e = psi.exp();
        e / (1.0 + e)
    }
}

/// Exact derivative-free Pólya-Gamma posterior mean precision
/// `omega_bar(psi) = (sigma(psi) - 1/2) / psi` (`BayesOp.nat_step`, `nat_pos`).
#[must_use]
pub fn pg_prec(psi: f64) -> f64 {
    if psi.abs() < 1.0e-6 {
        0.25 - (psi * psi) / 48.0
    } else {
        (sigm(psi) - 0.5) / psi
    }
}

/// Natural-precision Bayesian readout update (`BayesOp.nat_step`, `nat_bal`):
/// given readout weights `w_ro` (`vocab x dim`), hidden states `h`
/// (`dim x tokens`), and targets `labels` (`tokens`), returns
/// `(delta_w_ro, delta_h)` where each vocabulary row is normalized by its
/// accumulated Pólya-Gamma / softmax precision (visit-count invariant) and
/// `delta_h` is the exact contrastive residual `e_{y_t} - sum_v p_{t,v} e_v`.
#[must_use]
pub fn polya_readout(
    w_ro: &[f64],
    h: &[f64],
    labels: &[usize],
    vocab: usize,
    dim: usize,
    prior_prec: f64,
) -> (Vec<f64>, Vec<f64>) {
    let tokens = labels.len();
    let mut row_num = vec![0.0; vocab * dim];
    let mut row_prec = vec![prior_prec; vocab];
    let mut delta_h = vec![0.0; dim * tokens];

    for t in 0..tokens {
        let mut logits = vec![0.0; vocab];
        let mut max_l = f64::NEG_INFINITY;
        for v in 0..vocab {
            let mut acc = 0.0;
            let w_off = v * dim;
            for r in 0..dim {
                acc += w_ro[w_off + r] * h[r * tokens + t];
            }
            logits[v] = acc;
            if acc > max_l {
                max_l = acc;
            }
        }
        let mut probs = vec![0.0; vocab];
        let mut sum_e = 0.0;
        for v in 0..vocab {
            let e = (logits[v] - max_l).exp();
            probs[v] = e;
            sum_e += e;
        }
        let inv_z = 1.0 / sum_e.max(1.0e-30);
        let lse = max_l + sum_e.max(1.0e-30).ln();
        let y = labels[t];
        for v in 0..vocab {
            let p = probs[v] * inv_z;
            let diff = if v == y { 1.0 - p } else { -p };
            // Stick-breaking / one-vs-rest logit shift psi = logit_v -
            // logsumexp_{u != v} bounded cleanly by exact Pólya-Gamma precision
            // on centered logit (logit_v - lse + ln(V-1)).
            let psi = logits[v] - lse;
            let omega = pg_prec(psi).max(p * (1.0 - p));
            row_prec[v] += omega;
            let w_off = v * dim;
            for r in 0..dim {
                let hv = h[r * tokens + t];
                row_num[w_off + r] += diff * hv;
                delta_h[r * tokens + t] += diff * w_ro[w_off + r];
            }
        }
    }

    let mut delta_w = vec![0.0; vocab * dim];
    for v in 0..vocab {
        let inv_p = 1.0 / row_prec[v].max(1.0e-12);
        let w_off = v * dim;
        for r in 0..dim {
            delta_w[w_off + r] = row_num[w_off + r] * inv_p;
        }
    }
    (delta_w, delta_h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_vec(len: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((s >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn op_id() {
        let m = 6;
        let n = 8;
        let tokens = 48;
        let w = lcg_vec(m * n, 11);
        let x = lcg_vec(n * tokens, 29);
        let y = mat_mul(&w, &x, m, n, tokens);

        let spec = OpSpec {
            ridge: 1.0e-9,
            forgetting: 0.0,
            ns_iters: 18,
            ..OpSpec::default()
        };
        let state = OpState::new(m, n);
        let (_next, w_dual) = state.observe(&x, &y, tokens, spec);

        // Verify op_exact: w_dual == W^T without ever touching W.
        let mut max_err = 0.0f64;
        for i in 0..n {
            for j in 0..m {
                let err = (w_dual[i * m + j] - w[j * n + i]).abs();
                max_err = max_err.max(err);
            }
        }
        assert!(max_err < 1.0e-7, "op_exact max_err={max_err}");

        // Verify op_align on rank-deficient X (tokens = 3 < n = 8).
        let rank_def = 3;
        let x_small = lcg_vec(n * rank_def, 73);
        let y_small = mat_mul(&w, &x_small, m, n, rank_def);
        let rd_spec = OpSpec {
            ridge: 0.25,
            ns_iters: 18,
            ..OpSpec::default()
        };
        let (_s2, w_rd) = OpState::new(m, n).observe(&x_small, &y_small, rank_def, rd_spec);
        let r = lcg_vec(m, 97);
        let mut true_pb = vec![0.0; n];
        let mut est_pb = vec![0.0; n];
        for i in 0..n {
            for j in 0..m {
                true_pb[i] += w[j * n + i] * r[j];
                est_pb[i] += w_rd[i * m + j] * r[j];
            }
        }
        let align: f64 = true_pb.iter().zip(&est_pb).map(|(a, b)| a * b).sum();
        assert!(align > 0.0, "op_align violated: align={align}");
    }

    #[test]
    fn cell_unblind() {
        let t = 4096;
        let a = lcg_vec(t, 101);
        let b = lcg_vec(t, 211);
        let silu = |v: f64| v * sigm(v);
        let silu_d = |v: f64| {
            let s = sigm(v);
            s * (1.0 + v * (1.0 - s))
        };
        let z: Vec<f64> = (0..t).map(|i| silu(a[i]) * b[i]).collect();

        // Global linear slope on symmetric b is near zero (`cell_blind`).
        let global = cell_slope1d(&a, &z, 1, 1.0e-8);
        assert!(
            global[0].abs() < 0.05,
            "expected global blindness, got {}",
            global[0]
        );

        // Conditional 8x8 quantile-cell Bayesian regression unblinds both
        // inputs.
        let (sa, sb) = cell_gate2d(&a, &b, &z, 8, 1.0e-5);
        let mut dot_a = 0.0;
        let mut norm_a = 0.0;
        let mut dot_b = 0.0;
        let mut norm_b = 0.0;
        let mut true_a_sq = 0.0;
        let mut true_b_sq = 0.0;
        for i in 0..t {
            let ta = silu_d(a[i]) * b[i];
            let tb = silu(a[i]);
            dot_a += sa[i] * ta;
            norm_a += sa[i] * sa[i];
            true_a_sq += ta * ta;
            dot_b += sb[i] * tb;
            norm_b += sb[i] * sb[i];
            true_b_sq += tb * tb;
        }
        let cos_a = dot_a / (norm_a.sqrt() * true_a_sq.sqrt());
        let cos_b = dot_b / (norm_b.sqrt() * true_b_sq.sqrt());
        assert!(cos_a > 0.96, "cell_gate2d a cosine={cos_a}");
        assert!(cos_b > 0.96, "cell_gate2d b cosine={cos_b}");
    }

    #[test]
    fn polya_kron() {
        for &psi in &[-10.0, -2.5, -1.0e-4, 0.0, 1.0e-4, 1.7, 9.0] {
            let w = pg_prec(psi);
            assert!(
                w > 0.0 && w <= 0.25 + 1.0e-12,
                "nat_pos failed at {psi}: {w}"
            );
            let res = (w * psi - (sigm(psi) - 0.5)).abs();
            assert!(res < 1.0e-12, "nat_step residual {res} at {psi}");
            assert!((pg_prec(-psi) - w).abs() < 1.0e-12, "even symmetry failed");
        }
        // Verify exact Kronecker GL(m) x GL(n) invariance
        // (`KronScreen.kron_inv`).
        let m = 4;
        let n = 4;
        let tokens = 32;
        let x = lcg_vec(n * tokens, 313);
        let r = lcg_vec(m * tokens, 419);
        let spec = OpSpec {
            ridge: 1.0e-10,
            forgetting: 0.0,
            ns_iters: 20,
            ..OpSpec::default()
        };
        let y_dummy = vec![0.0; m * tokens];
        let (st, _) = OpState::new(m, n).observe(&x, &y_dummy, tokens, spec);
        let (_, dw1) = st.kron_step(&x, &r, tokens, spec);

        // Anisotropic diagonal rescaling B = diag(1, 2, 4, 8) on X and A =
        // diag(3, 1, 5, 2) on R.
        let scale_a = [3.0, 1.0, 5.0, 2.0];
        let scale_b = [1.0, 2.0, 4.0, 8.0];
        let mut x2 = x.clone();
        let mut r2 = r.clone();
        for i in 0..n {
            for s in 0..tokens {
                x2[i * tokens + s] *= scale_b[i];
            }
        }
        for i in 0..m {
            for s in 0..tokens {
                r2[i * tokens + s] *= scale_a[i];
            }
        }
        let (st2, _) = OpState::new(m, n).observe(&x2, &y_dummy, tokens, spec);
        let (_, dw2) = st2.kron_step(&x2, &r2, tokens, spec);
        // Exact GL x GL invariant: (A u)^T dW2 (B v) == u^T dW1 v =>
        // scale_a[i]*dw2[i,j]*scale_b[j] == dw1[i,j].
        let mut max_inv_err = 0.0f64;
        for i in 0..m {
            for j in 0..n {
                let lhs = scale_a[i] * dw2[i * n + j] * scale_b[j];
                let rhs = dw1[i * n + j];
                max_inv_err = max_inv_err.max((lhs - rhs).abs());
            }
        }
        assert!(max_inv_err < 1.0e-6, "kron_inv error={max_inv_err}");
    }

    #[test]
    fn chunk_tree() {
        let chunks = 4;
        let c = 3;
        let bank = 2;
        let dim = 4;
        let total = chunks * c;
        let intra = lcg_vec(chunks * c * c, 503);
        let alpha = lcg_vec(total * bank, 607);
        let beta = lcg_vec(bank * total, 701);
        let res = lcg_vec(total * dim, 809);

        let streamed = chunk_credit(&intra, &alpha, &beta, &res, chunks, c, bank, dim);
        let mut direct = vec![0.0; total * dim];
        for cs in 0..chunks {
            for is in 0..c {
                let s = cs * c + is;
                for ct in cs..chunks {
                    let j0 = if ct == cs { is } else { 0 };
                    for jt in j0..c {
                        let t = ct * c + jt;
                        let a_ts = if ct == cs {
                            intra[cs * c * c + jt * c + is]
                        } else {
                            (0..bank)
                                .map(|u| alpha[t * bank + u] * beta[u * total + s])
                                .sum()
                        };
                        for d in 0..dim {
                            direct[s * dim + d] += a_ts * res[t * dim + d];
                        }
                    }
                }
            }
        }
        let max_err = streamed
            .iter()
            .zip(&direct)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1.0e-12, "chunk_fact mismatch={max_err}");

        // Verify LogCov.tree_spike exact O(log n)-depth full-rank spike inverse
        // on n = 16.
        let n = 16;
        let v = lcg_vec(n, 911);
        let x = lcg_vec(n, 997);
        let lam = 0.7;
        let q = 2.3;
        let tree = TreeRot::from_vec(&v);
        let y = tree.spike_inv(lam, q, &x);
        // Verify (lam I + q v v^T) y == x.
        let vy: f64 = v.iter().zip(&y).map(|(a, b)| a * b).sum();
        let spike_err = (0..n)
            .map(|i| (lam * y[i] + q * vy * v[i] - x[i]).abs())
            .fold(0.0f64, f64::max);
        assert!(spike_err < 1.0e-12, "tree_spike residual={spike_err}");
    }
}
