use baux::semantics::gaussian::{ZIGGURAT, bits as gaussian_bits};
use baux::semantics::optimizer::MAX_HISTORY;
use baux::semantics::tensor::key as tensor_key;

pub(super) const SKETCH_DIM: usize = 64;
const SEED_XOR: u64 = 0x8ebc_6af0_9c88_c6e3;
const TAIL_R: f32 = 3.654_152_9;
const UNIFORM_SCALE: f32 = 0.000_000_059_604_645;

#[inline]
fn uniform_open(bits: u32) -> f32 {
    ((((bits >> 8) + 1) as f32) * UNIFORM_SCALE).min(0.999_999_94)
}

fn sample_tail(seed: u64, key: u64, element: u64, attempt: u32, signed: i32) -> f32 {
    let mut tail = 0_u32;
    loop {
        let x = -uniform_open(gaussian_bits(
            seed,
            key,
            element,
            attempt.wrapping_add(tail),
            1,
        ))
        .ln()
            / TAIL_R;
        let y = -uniform_open(gaussian_bits(
            seed,
            key,
            element,
            attempt.wrapping_add(tail),
            2,
        ))
        .ln();
        if 2.0 * y >= x * x {
            return if signed < 0 { -TAIL_R - x } else { TAIL_R + x };
        }
        tail = tail.wrapping_add(1);
    }
}

fn sample_normal(seed: u64, key: u64, element: u64) -> f64 {
    let tables = &*ZIGGURAT;
    let mut attempt = 0_u32;
    loop {
        let bits = gaussian_bits(seed, key, element, attempt, 0);
        let signed = bits as i32;
        let layer = (bits & 255) as usize;
        let magnitude = if signed < 0 {
            (!bits).wrapping_add(1)
        } else {
            bits
        };
        let sample = signed as f32 * tables.widths[layer];
        if magnitude < tables.thresholds[layer] {
            return f64::from(sample);
        }
        if layer == 0 {
            return f64::from(sample_tail(seed, key, element, attempt, signed));
        }
        let u = uniform_open(gaussian_bits(seed, key, element, attempt, 1));
        let density =
            tables.densities[layer] + u * (tables.densities[layer - 1] - tables.densities[layer]);
        if density < (-0.5 * sample * sample).exp() {
            return f64::from(sample);
        }
        attempt = attempt.wrapping_add(1);
    }
}

fn unit_direction(seed: u64) -> [f64; SKETCH_DIM] {
    const FAMILIES: [&str; 8] = [
        "embedding_readout",
        "qkv",
        "attention_output",
        "router",
        "expert_gate_up",
        "expert_down",
        "mhc_attention_predictor",
        "mhc_moe_predictor",
    ];
    let mixed = seed ^ SEED_XOR;
    let mut vec = [0.0_f64; SKETCH_DIM];
    let mut norm_sq = 0.0_f64;
    for (idx, slot) in vec.iter_mut().enumerate() {
        let key = tensor_key(FAMILIES[idx % FAMILIES.len()]);
        let draw = sample_normal(mixed, key, idx as u64);
        *slot = draw;
        norm_sq += draw * draw;
    }
    if norm_sq > 0.0 && norm_sq.is_finite() {
        let inv = norm_sq.sqrt().recip();
        for value in &mut vec {
            *value *= inv;
        }
    } else {
        vec[0] = 1.0;
    }
    vec
}

#[derive(Clone, Copy)]
struct StepRecord {
    base_slot: usize,
    radius: f32,
    seed: u64,
}

/// Host-only O(H) geometry tracker over the exact `materialize_gaussian` PRNG
/// stream so candidate pools receive distinct, Euclidean-consistent squared
/// distances to every history slot without extra GPU memory.
pub(super) struct SeedGeometry {
    steps: Vec<StepRecord>,
    coords: Vec<[f64; SKETCH_DIM]>,
}

impl SeedGeometry {
    pub(super) fn new() -> Self {
        Self {
            steps: vec![
                StepRecord {
                    base_slot: usize::MAX,
                    radius: 0.0,
                    seed: 0,
                };
                MAX_HISTORY
            ],
            coords: vec![[0.0; SKETCH_DIM]; MAX_HISTORY],
        }
    }

    pub(super) fn candidate(&self, base_slot: usize, radius: f32, seed: u64) -> [f64; SKETCH_DIM] {
        let r = f64::from(radius);
        let dir = unit_direction(seed);
        let mut coord = self.coords[base_slot];
        for (value, step) in coord.iter_mut().zip(dir) {
            *value += r * step;
        }
        coord
    }

    pub(super) fn distance_row(
        &self,
        history_len: usize,
        base_slot: usize,
        radius: f32,
        seed: u64,
        coord: &[f64; SKETCH_DIM],
    ) -> Vec<f64> {
        let r2 = f64::from(radius).powi(2);
        (0..history_len)
            .map(|j| {
                if j == base_slot {
                    r2
                } else if self.steps[j].base_slot == base_slot
                    && self.steps[j].seed == seed
                    && self.steps[j].radius.to_bits() == radius.to_bits()
                {
                    0.0
                } else {
                    let mut d2 = 0.0_f64;
                    for (a, b) in coord.iter().zip(&self.coords[j]) {
                        let diff = a - b;
                        d2 += diff * diff;
                    }
                    d2.max(0.0)
                }
            })
            .collect()
    }

    pub(super) fn record(
        &mut self,
        slot: usize,
        base_slot: usize,
        radius: f32,
        seed: u64,
        coord: [f64; SKETCH_DIM],
    ) {
        self.steps[slot] = StepRecord {
            base_slot,
            radius,
            seed,
        };
        self.coords[slot] = coord;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baux::semantics::optimizer::surrogate::AcquisitionRule;
    use baux::semantics::optimizer::{NeighborValueEstimator, SurrogateSpec};

    #[test]
    fn test_rows() {
        let mut history = NeighborValueEstimator::with_spec(
            0.0,
            0.01,
            7,
            SurrogateSpec {
                neighbors: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let mut geom = SeedGeometry::new();
        for (idx, (radius, seed, value, accept)) in [
            (0.05_f32, 101_u64, 0.25_f32, true),
            (0.05_f32, 202_u64, -0.40_f32, false),
            (0.04_f32, 303_u64, 0.60_f32, true),
        ]
        .into_iter()
        .enumerate()
        {
            let base = history.base_slot();
            let coord = geom.candidate(base, radius, seed);
            let row = geom.distance_row(history.len(), base, radius, seed, &coord);
            assert_eq!(row.len(), idx + 1);
            assert!((row[base] - f64::from(radius).powi(2)).abs() <= 1e-12);
            let (next, slot) = history.append(&row, value, 0.01, accept).unwrap();
            history = next;
            geom.record(slot, base, radius, seed, coord);
        }
        assert_eq!(history.len(), 4);
        let base = history.base_slot();
        let radius = 0.03_f32;
        let r2 = f64::from(radius).powi(2);
        let seeds: Vec<u64> = (0..8).map(|i| 1000 + i * 17).collect();
        let rows: Vec<Vec<f64>> = seeds
            .iter()
            .map(|&seed| {
                let coord = geom.candidate(base, radius, seed);
                geom.distance_row(history.len(), base, radius, seed, &coord)
            })
            .collect();
        for row in &rows {
            assert_eq!(row.len(), history.len());
            assert_eq!(row[base], r2);
            assert!(row.iter().all(|&d| d.is_finite() && d >= 0.0));
        }
        for i in 0..rows.len() {
            for j in (i + 1)..rows.len() {
                assert_ne!(
                    rows[i], rows[j],
                    "distinct seeds {i} and {j} collapsed to identical distance rows"
                );
            }
        }
        // Re-proposing an already-recorded (base_slot, radius, seed) step
        // yields exact 0.0.
        let dup_coord = geom.candidate(1, 0.05, 202);
        let dup_row = geom.distance_row(history.len(), 1, 0.05, 202, &dup_coord);
        assert_eq!(dup_row[2], 0.0);
    }

    #[test]
    fn test_pool() {
        let mut history = NeighborValueEstimator::with_spec(
            0.0,
            0.01,
            13,
            SurrogateSpec {
                neighbors: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let mut geom = SeedGeometry::new();
        for (radius, seed, value, accept) in [
            (0.05_f32, 11_u64, 0.30_f32, true),
            (0.05_f32, 22_u64, -0.50_f32, false),
            (0.05_f32, 33_u64, 0.80_f32, true),
            (0.04_f32, 44_u64, -0.20_f32, false),
            (0.04_f32, 55_u64, 1.10_f32, true),
        ] {
            let base = history.base_slot();
            let coord = geom.candidate(base, radius, seed);
            let row = geom.distance_row(history.len(), base, radius, seed, &coord);
            let (next, slot) = history.append(&row, value, 0.01, accept).unwrap();
            history = next;
            geom.record(slot, base, radius, seed, coord);
        }
        assert!(!history.is_initializing());
        let base = history.base_slot();
        let radius = 0.04_f32;
        let rows: Vec<Vec<f64>> = (0..8)
            .map(|c| {
                let seed = 5000 + c * 31;
                let coord = geom.candidate(base, radius, seed);
                geom.distance_row(history.len(), base, radius, seed, &coord)
            })
            .collect();
        let ucb = history
            .select_pool(&rows, 5, AcquisitionRule::Ucb { beta: 1.5 }, None)
            .unwrap();
        assert!(!ucb.initializing);
        let first_mean = ucb.pool_predictions[0].0;
        let first_score = ucb.pool_predictions[0].2;
        assert!(
            ucb.pool_predictions
                .iter()
                .any(|&(m, _, _)| (m - first_mean).abs() > 1e-6),
            "UCB posterior means collapsed across distinct candidate seeds"
        );
        assert!(
            ucb.pool_predictions
                .iter()
                .any(|&(_, _, s)| (s - first_score).abs() > 1e-6),
            "UCB acquisition scores collapsed across distinct candidate seeds"
        );
        let best_score = ucb
            .pool_predictions
            .iter()
            .map(|&(_, _, s)| s)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((ucb.candidate.score - best_score).abs() <= 1e-6);

        let ts = history
            .select_pool(&rows, 5, AcquisitionRule::Thompson { seed: 42 }, None)
            .unwrap();
        let ts_first = ts.pool_predictions[0].2;
        assert!(
            ts.pool_predictions
                .iter()
                .any(|&(_, _, s)| (s - ts_first).abs() > 1e-6),
            "Thompson acquisition scores collapsed across distinct candidate seeds"
        );
    }
}
