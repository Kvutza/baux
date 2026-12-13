extern crate self as baux;

pub use baux_artifact as artifact;

#[path = "."]
pub mod neighbor_index {
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub mod distance;
    pub mod error;
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub mod index;
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub mod lgnsrch;
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub mod merge;
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub mod mmap_store;
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub mod observation;
    pub mod parallel;
    pub mod residency;
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub mod smnsrch;
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub mod store;
    pub mod tuning;

    pub use error::BpannError;
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub use index::{BpannIndex, IncrementalIndex};
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub use lgnsrch::{SearchPendingArgs, search_indexed};
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub use observation::{MAX_DIM, MAX_STRIDE, remove_store};
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub use store::{
        BpannBackend, PAPER_URL, resident_cache, search_pending, soft_build, soft_publish,
    };
    #[cfg(not(all(feature = "disk-bpann", not(target_arch = "wasm32"))))]
    pub fn remove_store(work_dir: &std::path::Path) -> std::io::Result<()> {
        if work_dir.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "Disk storage is unavailable in wasm32 or without disk-bpann",
            ));
        }
        Ok(())
    }
    pub use residency::{Residency, ResidencyPolicy};
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub use smnsrch::{
        N_LIMIT, OrderedF32, RankL2Args, ScoreQueriesFlat, load_cache, rank_l2, score_flat,
        score_queries, topk_l2,
    };
    pub use tuning::{
        BpannTuning, EXHAUSTIVE_LIMIT, INDEX_MIN, PENDING_HARD, PENDING_SOFT, SKIP_LIMIT,
        STRUCTURED_LIMIT,
    };

    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub type TreeBackend = BpannBackend;
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    pub type TreeIndex = BpannIndex;
    pub type TreeTuning = BpannTuning;
    pub type TreeError = BpannError;

    #[cfg(all(test, feature = "disk-bpann", not(target_arch = "wasm32")))]
    mod acceptance_tests;
}

pub use neighbor_index::*;
