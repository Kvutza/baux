//! Standard normal approximations, Gauss-Hermite quadrature, and orthogonal LHS
//! CRN shocks.

use ndarray::Array2;

use crate::hash::Prng;

#[inline(always)]
fn norm_pdf(z: f64) -> f64 {
    const INV_SQRT2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT2PI * (-0.5 * z * z).exp()
}

#[inline(always)]
fn norm_cdf(z: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 rational approximation (max error < 1.5e-7).
    let x = z * core::f64::consts::FRAC_1_SQRT_2;
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erfc_ax = poly * (-ax * ax).exp();
    if x >= 0.0 {
        1.0 - 0.5 * erfc_ax
    } else {
        0.5 * erfc_ax
    }
}

#[inline(always)]
fn norm_inv(p: f64) -> f64 {
    // Acklam's rational approximation to the standard normal quantile (max
    // error < 1.15e-9).
    let pc = p.clamp(1e-12, 1.0 - 1e-12);
    const A: [f64; 6] = [
        -39.696_830_286_653_76,
        220.946_098_424_520_5,
        -275.928_510_446_968_7,
        138.357_751_867_269,
        -30.664_798_066_147_16,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -54.476_098_798_224_06,
        161.585_836_858_040_9,
        -155.698_979_859_886_6,
        66.801_311_887_719_72,
        -13.280_681_552_885_72,
    ];
    const C: [f64; 6] = [
        -0.007_784_894_002_430_293,
        -0.322_396_458_041_136_5,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        0.007_784_695_709_041_462,
        0.322_467_129_070_039_8,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;
    if pc < P_LOW {
        let q = (-2.0 * pc.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if pc <= P_HIGH {
        let q = pc - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - pc).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Exact probabilist's Gauss-Hermite quadrature nodes and weights $(z_m, w_m)$
/// integrating $\mathbb{E}_{Z \sim \mathcal{N}(0,1)}[g(Z)] \approx \sum_m w_m
/// g(z_m)$ (`[WF19]`, Wu & Frazier, NeurIPS 2019).
pub(super) fn gh_rule(m: usize) -> Option<Vec<(f64, f64)>> {
    match m {
        1 => Some(vec![(0.0, 1.0)]),
        2 => Some(vec![(-1.0, 0.5), (1.0, 0.5)]),
        3 => {
            let r = 3.0_f64.sqrt();
            Some(vec![(-r, 1.0 / 6.0), (0.0, 2.0 / 3.0), (r, 1.0 / 6.0)])
        }
        4 => {
            let s6 = 6.0_f64.sqrt();
            let z1 = (3.0 - s6).sqrt();
            let z2 = (3.0 + s6).sqrt();
            let w1 = (3.0 + s6) / 12.0;
            let w2 = (3.0 - s6) / 12.0;
            Some(vec![(-z2, w2), (-z1, w1), (z1, w1), (z2, w2)])
        }
        5 => {
            let s10 = 10.0_f64.sqrt();
            let z1 = (5.0 - s10).sqrt();
            let z2 = (5.0 + s10).sqrt();
            let w1 = (7.0 + 2.0 * s10) / 60.0;
            let w2 = (7.0 - 2.0 * s10) / 60.0;
            Some(vec![
                (-z2, w2),
                (-z1, w1),
                (0.0, 8.0 / 15.0),
                (z1, w1),
                (z2, w2),
            ])
        }
        6 => {
            let theta = (0.4_f64.sqrt()).acos();
            let amp = 2.0 * 10.0_f64.sqrt();
            let mut pos = [0.0_f64; 3];
            for (k, slot) in pos.iter_mut().enumerate() {
                let u = amp * ((theta + 2.0 * core::f64::consts::PI * (k as f64)) / 3.0).cos();
                *slot = (u + 5.0).max(0.0).sqrt();
            }
            pos.sort_by(|a, b| a.total_cmp(b));
            let weight = |z: f64| {
                let z2 = z * z;
                let he5 = z * (z2 * z2 - 10.0 * z2 + 15.0);
                20.0 / (he5 * he5)
            };
            let (z1, z2, z3) = (pos[0], pos[1], pos[2]);
            let (w1, w2, w3) = (weight(z1), weight(z2), weight(z3));
            Some(vec![
                (-z3, w3),
                (-z2, w2),
                (-z1, w1),
                (z1, w1),
                (z2, w2),
                (z3, w3),
            ])
        }
        _ => None,
    }
}

/// Construct standardized Common Random Number shocks `(z_crn, weights)` of
/// shape `((m_fant, q), m_fant)`.
pub(super) fn make_shocks(m_fant: usize, q: usize, mut rng: Prng) -> (Array2<f64>, Vec<f64>, Prng) {
    if q == 1
        && let Some(rule) = gh_rule(m_fant)
    {
        let mut z = Array2::<f64>::zeros((m_fant, 1));
        let mut w = Vec::with_capacity(m_fant);
        for (f, &(zf, wf)) in rule.iter().enumerate() {
            z[[f, 0]] = zf;
            w.push(wf);
        }
        return (z, w, rng);
    }

    let mut z = Array2::<f64>::zeros((m_fant, q));
    let mut perm: Vec<usize> = (0..m_fant).collect();
    for i in 0..q {
        for f in (1..m_fant).rev() {
            let (next_rng, raw) = rng.next_u64();
            rng = next_rng;
            let swap_idx = (raw as usize) % (f + 1);
            perm.swap(f, swap_idx);
        }
        for f in 0..m_fant {
            let (next_rng, raw) = rng.next_u64();
            rng = next_rng;
            let u = (((raw >> 11) as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0);
            let p_lhs = ((perm[f] as f64) + u) / (m_fant as f64);
            z[[f, i]] = norm_inv(p_lhs);
        }
    }
    let w = vec![1.0 / (m_fant as f64); m_fant];
    (z, w, rng)
}

/// Exact analytical Gaussian Expected Improvement `E[max(0, Y - tau)]` for
/// `Y ~ N(mu, sigma^2)`.
#[inline(always)]
pub(crate) fn gauss_ei(mu: f64, sigma: f64, tau: f64) -> f64 {
    let diff = mu - tau;
    if sigma <= 1e-12 || !sigma.is_finite() {
        return diff.max(0.0);
    }
    let z = diff / sigma;
    if z <= -8.0 {
        0.0
    } else if z >= 8.0 {
        diff
    } else {
        (diff * norm_cdf(z) + sigma * norm_pdf(z)).max(0.0)
    }
}
