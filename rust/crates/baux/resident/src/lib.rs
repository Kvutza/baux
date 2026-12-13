//! Apple Silicon resident Metal 4 optimizer and GPU search engine.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod resident_metal;
pub mod search;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use resident_metal::*;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use resident_metal::{
    MetalMemoryInfo as DeviceMemoryInfo, ParamBlock as MetalParamBlock,
    ProposalProfile as MetalProfileInfo, ProposalProfile as ProfileInfo,
    Proposals as MetalProposals, SearchState as MetalSearchState, memory_info as metal_memory_info,
    upload as metal_upload,
};
pub use search::DeviceView;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub use search::TrialOutcome;
