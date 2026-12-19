//! Pure feature-free optimization foundation: trust regions, MoRBO,
//! acquisition, coordinates, procedural pools, observations, and row slabs.

extern crate alloc;

pub use ::semantics;
pub use artcore as artifact;
pub use index as neighbor_index;
pub use leaf::{error, metric_seed, metric_sobol, weights};

pub(crate) mod baux {
    pub use ::semantics;
    pub use artcore as artifact;
    pub use index as neighbor_index;
}

pub mod acquisition;
pub mod candidates_fast;
pub mod checkpoint;
pub mod coord_space;
pub mod coordinate;
pub mod coordinate_flat;
pub mod coordinate_scalar;
pub mod draw;
pub mod enn_math;
pub mod exact;
pub mod file_config;
pub mod forward_program;
pub mod hash;
pub mod hypervolume;
pub mod incumbent_tracker;
pub mod metric_loo;
pub mod metric_rng;
pub mod metric_rows;
pub mod metric_weights;
pub mod morbo;
pub mod ndtri;
pub mod objective_observation;
pub mod optimizer_mu;
pub mod params;
pub mod procedural_pool;
pub mod proposal_distribution;
pub mod response_observation;
pub mod scratch;
pub mod sense;
pub mod snapshot_io;
pub mod stats;
pub mod surrogate_api;
pub mod ticket;
pub mod trust_region;
pub mod y_bounds;
