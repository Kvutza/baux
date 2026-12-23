//! Independent policy choices for regional search.
//!
//! Eriksson et al., "Scalable Global Optimization via Local Bayesian
//! Optimization", NeurIPS 2019 (`arXiv:1910.01739`), motivate multiple local
//! models with global sample allocation.
//! MTRBO's region roles motivate making numerical method and acquisition
//! choices explicit (Sourav Das, Debjani Chakraborty, and Pabitra Mitra, 2026,
//! `arXiv:2605.06618`).
//! The concrete variants below are baux rules; they are not claimed to be the
//! cited papers' algorithms.
//! APOSMM's start separation is a related algorithmic reference:
//! Jeffrey Larson and Stefan M. Wild, "Asynchronously parallel optimization
//! solver for finding multiple minima", Math. Program. Comput. 10(1):99-132
//! (2018). Candidate maximin below is not APOSMM's full start-eligibility rule.

pub use baux::semantics::optimizer::portfolio::{
    AllocationPolicy, RegionController, RestartCenterPolicy, RestartCenterSelection,
    RestartMemoryPolicy, SharingPolicy,
};
use baux::semantics::optimizer::portfolio::{contains_ball, contains_box};
use ndarray::{Array1, ArrayView1};

use super::MultiTrustRegionState;
use crate::hash::Prng;
use crate::trust_region::TrustRegionError;

impl MultiTrustRegionState {
    /// Sample a replacement center using this state's configured policy.
    /// The first candidate is used when no other slot is active; candidates
    /// are always fully drawn so paired selection rules consume the same RNG.
    pub fn choose_center(
        &self,
        region: usize,
        rng: Prng,
    ) -> Result<(Array1<f64>, Prng), TrustRegionError> {
        if region >= self.num_regions {
            return Err(TrustRegionError::InvalidParameter(
                "restart region is out of bounds".into(),
            ));
        }
        let policy = self.config.restart_center_policy;
        let (mut best, mut rng) = self.draw_center(rng);
        let mut best_distance = self.nearest_distance(region, &best);
        for _ in 1..policy.candidates {
            let (candidate, next_rng) = self.draw_center(rng);
            rng = next_rng;
            if policy.selection == RestartCenterSelection::Maximin {
                let distance = self.nearest_distance(region, &candidate);
                if distance > best_distance {
                    best = candidate;
                    best_distance = distance;
                }
            }
        }
        Ok((best, rng))
    }

    fn draw_center(&self, mut rng: Prng) -> (Array1<f64>, Prng) {
        let mut vals = Vec::with_capacity(self.num_dim);
        for _ in 0..self.num_dim {
            let (next, v) = rng.range_f64(0.0, 1.0);
            rng = next;
            vals.push(v);
        }
        (Array1::from(vals), rng)
    }

    fn nearest_distance(&self, region: usize, candidate: &Array1<f64>) -> f64 {
        (0..self.num_regions)
            .filter(|&slot| slot != region && self.active_mask[slot])
            .map(|slot| {
                candidate
                    .iter()
                    .zip(self.centers.row(slot))
                    .map(|(&a, &b)| (a - b).powi(2))
                    .sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min)
    }
    /// Decide local-model relevance separately from proposal origin and credit.
    pub(crate) fn accepts(
        &self,
        region: usize,
        observation: usize,
        x: &ArrayView1<f64>,
        lb: &Array1<f64>,
        ub: &Array1<f64>,
        origins: Option<&[usize]>,
    ) -> bool {
        let x_slice = x.as_slice().expect("row view is contiguous");
        let lb_slice = lb.as_slice().expect("lb is contiguous");
        let ub_slice = ub.as_slice().expect("ub is contiguous");
        match self.config.sharing_policy {
            SharingPolicy::BoxContain => contains_box(self.num_dim, x_slice, lb_slice, ub_slice),
            SharingPolicy::EllipsoidBall => {
                contains_ball(self.num_dim, x_slice, lb_slice, ub_slice)
            }
            SharingPolicy::OriginOnly => origins.is_some_and(|ids| ids[observation] == region),
            SharingPolicy::NearestCenter => {
                let distance = distance_to(self, region, x);
                (0..self.num_regions)
                    .filter(|&other| other != region && self.active_mask[other])
                    .all(|other| distance_to(self, other, x) >= distance)
            }
        }
    }
}

pub(super) fn distance_to(
    state: &MultiTrustRegionState,
    region: usize,
    x: &ArrayView1<f64>,
) -> f64 {
    let center = state.centers.row(region);
    (0..state.num_dim).map(|d| (x[d] - center[d]).powi(2)).sum()
}

impl MultiTrustRegionState {
    pub(crate) fn restart_memory(&self) -> RestartMemoryPolicy {
        self.config.restart_memory_policy
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use crate::hash::Prng;
    use crate::optimizer::{MultiTrustRegionConfig, MultiTrustRegionState};
    use crate::trust_region::TRLengthConfig;

    use super::{AllocationPolicy, RestartCenterPolicy, RestartCenterSelection};

    #[test]
    fn restartpolicy() {
        let centers = array![[0.1, 0.1], [0.8, 0.8]];
        let initial = Prng::from_seed(7);
        let mut config = MultiTrustRegionConfig::new(2, TRLengthConfig::default());
        config.restart_center_policy = RestartCenterPolicy {
            candidates: 64,
            selection: RestartCenterSelection::First,
        };
        let (first, initial) =
            MultiTrustRegionState::new(2, config.clone(), Some(&centers.view()), initial).unwrap();
        config.restart_center_policy.selection = RestartCenterSelection::Maximin;
        let (maximin, initial) =
            MultiTrustRegionState::new(2, config, Some(&centers.view()), initial).unwrap();
        let left = Prng::from_seed(11);
        let right = Prng::from_seed(11);
        let (uniform, left) = first.choose_center(0, left).unwrap();
        let (distant, right) = maximin.choose_center(0, right).unwrap();
        let distance = |point: &ndarray::Array1<f64>| {
            point
                .iter()
                .zip(centers.row(1))
                .map(|(&a, &b)| (a - b).powi(2))
                .sum::<f64>()
        };
        assert!(distance(&distant) >= distance(&uniform));
        assert_eq!(left.next_u64().1, right.next_u64().1);

        let baseline = Prng::from_seed(13);
        let sampled = Prng::from_seed(13);
        let (baseline, e0) = baseline.range_f64(0.0, 1.0);
        let (baseline, e1) = baseline.range_f64(0.0, 1.0);
        let expected = ndarray::Array1::from_vec(vec![e0, e1]);
        let mut one = MultiTrustRegionConfig::new(2, TRLengthConfig::default());
        one.restart_center_policy = RestartCenterPolicy::default();
        let (state, _) =
            MultiTrustRegionState::new(2, one, Some(&centers.view()), initial).unwrap();
        let (got, sampled) = state.choose_center(0, sampled).unwrap();
        assert_eq!(got, expected);
        assert_eq!(sampled.next_u64().1, baseline.next_u64().1);
    }

    #[test]
    fn balancedallocation() {
        let rng = Prng::from_seed(1);
        let mut config = MultiTrustRegionConfig::new(3, TRLengthConfig::default());
        config.allocation_policy = AllocationPolicy::LeastTrials;
        let (state, _) = MultiTrustRegionState::new(1, config, None, rng).unwrap();
        let plan = state
            .allocate_with(5, &array![100.0, -5.0, 0.0].view())
            .unwrap();
        assert_eq!(
            plan.iter().map(|batch| batch.region).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(
            plan.iter().map(|batch| batch.len).collect::<Vec<_>>(),
            [2, 2, 1]
        );
        assert_eq!(
            plan.iter().map(|batch| batch.start).collect::<Vec<_>>(),
            [0, 2, 4]
        );
    }

    #[test]
    fn balancedhistory() {
        let rng = Prng::from_seed(1);
        let mut config = MultiTrustRegionConfig::new(3, TRLengthConfig::default());
        config.allocation_policy = AllocationPolicy::LeastTrials;
        let (mut state, _) = MultiTrustRegionState::new(1, config, None, rng).unwrap();
        let utility = array![100.0, -5.0, 0.0];
        for expected in [0, 1, 2, 0, 1, 2] {
            let plan = state.allocate_with(1, &utility.view()).unwrap();
            assert_eq!(plan.len(), 1);
            assert_eq!(plan[0].region, expected);
            state.ledger = state.ledger.observe(expected, &[0.0], 0.0).unwrap();
        }
    }
}
