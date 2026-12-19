//! Reverse-chunk causal value credit (`BayesOp.chunk_exact`, `chunk_fact`) and
//! `O(log n)`-depth dyadic orthogonal Givens butterflies (`LogCov.tree_orth`,
//! `tree_elim`, `tree_spike`).

use alloc::vec;
use alloc::vec::Vec;

/// Exact streaming reverse-chunk causal value credit (`BayesOp.chunk_exact`,
/// `chunk_fact`): combines exact intra-chunk attention weights `intra`
/// (`chunks x c x c`) with compact cross-chunk summary attention
/// `alpha` (`chunks x c x bank`) and `beta` (`bank x chunks x c`) in `O(bank *
/// d)` streaming memory with zero dropped cross-chunk terms.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn chunk_credit(
    intra: &[f64],
    alpha: &[f64],
    beta: &[f64],
    residual: &[f64],
    chunks: usize,
    chunk_size: usize,
    bank: usize,
    dim: usize,
) -> Vec<f64> {
    let total = chunks * chunk_size;
    let mut out = vec![0.0; total * dim];
    let mut bank_acc = vec![0.0; bank * dim];

    for c in (0..chunks).rev() {
        let base_tok = c * chunk_size;
        for i in 0..chunk_size {
            let s = base_tok + i;
            let o_off = s * dim;
            for u in 0..bank {
                let b_val = beta[u * total + s];
                let u_off = u * dim;
                for r in 0..dim {
                    out[o_off + r] += b_val * bank_acc[u_off + r];
                }
            }
        }
        let intra_chunk = c * chunk_size * chunk_size;
        for i in 0..chunk_size {
            let s = base_tok + i;
            let o_off = s * dim;
            for j in i..chunk_size {
                let t = base_tok + j;
                let a_val = intra[intra_chunk + j * chunk_size + i];
                let r_off = t * dim;
                for r in 0..dim {
                    out[o_off + r] += a_val * residual[r_off + r];
                }
            }
        }
        for j in 0..chunk_size {
            let t = base_tok + j;
            let r_off = t * dim;
            let a_off = t * bank;
            for u in 0..bank {
                let a_val = alpha[a_off + u];
                let u_off = u * dim;
                for r in 0..dim {
                    bank_acc[u_off + r] += a_val * residual[r_off + r];
                }
            }
        }
    }
    out
}

/// `O(log n)`-depth dyadic orthogonal Givens butterfly (`LogCov.treeRot`,
/// `tree_orth`, `tree_elim`, `tree_spike`) rotating an arbitrary `2^k`-vector
/// `v` to `||v|| e_0` in `O(n)` parameters and `O(log n)` parallel depth.
#[derive(Clone, Debug, PartialEq)]
pub struct TreeRot {
    pub stages: Vec<Vec<(f64, f64)>>,
    pub sign0: f64,
    pub norm: f64,
}

impl TreeRot {
    /// Constructs the exact dyadic Givens butterfly for any power-of-two vector
    /// `v`.
    #[must_use]
    pub fn from_vec(v: &[f64]) -> Self {
        let n = v.len();
        assert!(n > 0 && n.is_power_of_two(), "TreeRot requires 2^k length");
        let mut cur = v.to_vec();
        let mut stages = Vec::new();
        while cur.len() > 1 {
            let half = cur.len() / 2;
            let mut stage = Vec::with_capacity(half);
            let mut next = Vec::with_capacity(half);
            for q in 0..half {
                let x = cur[2 * q];
                let y = cur[2 * q + 1];
                let r = (x * x + y * y).sqrt();
                if r == 0.0 {
                    stage.push((1.0, 0.0));
                } else {
                    stage.push((x / r, y / r));
                }
                next.push(r);
            }
            stages.push(stage);
            cur = next;
        }
        let sign0 = if cur[0] >= 0.0 { 1.0 } else { -1.0 };
        let norm = cur[0].abs();
        Self {
            stages,
            sign0,
            norm,
        }
    }

    /// Applies `Q * x` in `O(n)` work and `O(log n)` depth.
    #[must_use]
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        let n = x.len();
        let mut buf = x.to_vec();
        let mut stride = 1usize;
        for stage in &self.stages {
            let step = stride * 2;
            for (q, &(c, s)) in stage.iter().enumerate() {
                let i0 = q * step;
                let i1 = i0 + stride;
                let a = buf[i0];
                let b = buf[i1];
                buf[i0] = c * a + s * b;
                buf[i1] = -s * a + c * b;
            }
            stride = step;
        }
        if n > 0 {
            buf[0] *= self.sign0;
        }
        buf
    }

    /// Applies `Q^T * y` in `O(n)` work and `O(log n)` depth.
    #[must_use]
    pub fn apply_t(&self, y: &[f64]) -> Vec<f64> {
        let n = y.len();
        let mut buf = y.to_vec();
        if n > 0 {
            buf[0] *= self.sign0;
        }
        let mut stride = n / 2;
        for stage in self.stages.iter().rev() {
            let step = stride * 2;
            for (q, &(c, s)) in stage.iter().enumerate() {
                let i0 = q * step;
                let i1 = i0 + stride;
                let a = buf[i0];
                let b = buf[i1];
                buf[i0] = c * a - s * b;
                buf[i1] = s * a + c * b;
            }
            stride /= 2;
        }
        buf
    }

    /// Exact full-rank spike inverse `(lam I + q v v^T)^{-1} x = Q^T D^{-1} Q
    /// x` (`LogCov.tree_spike`) in `O(n)` work without forming an `n x n`
    /// matrix.
    #[must_use]
    pub fn spike_inv(&self, lam: f64, q: f64, x: &[f64]) -> Vec<f64> {
        let mut z = self.apply(x);
        if !z.is_empty() {
            let top = lam + q * self.norm * self.norm;
            z[0] /= top;
            for val in z.iter_mut().skip(1) {
                *val /= lam;
            }
        }
        self.apply_t(&z)
    }
}
