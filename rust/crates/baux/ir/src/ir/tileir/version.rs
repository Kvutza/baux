//! NVIDIA CUDA Tile IR bytecode/MLIR version definitions and architecture gate.

/// Supported NVIDIA CUDA Tile IR bytecode/MLIR versions
/// (`cutile-ir/src/bytecode/enums.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TileIrVersion {
    V13_2,
    V13_3,
    V13_4,
}

impl TileIrVersion {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::V13_2 => "13.2",
            Self::V13_3 => "13.3",
            Self::V13_4 => "13.4",
        }
    }
}

/// Verified architecture-to-version gate from `cutile-ir/src/requirements.rs`:
/// - `< sm_80`: unsupported
/// - `sm_90` (Hopper H100/H200): requires `V13_3` (CUDA 13.3+)
/// - `sm_80..89`, `sm_100..121` (Ampere/Ada/Blackwell): requires `V13_2+`.
pub const fn supports_tileir(sm_major: u32, sm_minor: u32, ver: TileIrVersion) -> bool {
    let sm = sm_major * 10 + sm_minor;
    if sm < 80 {
        return false;
    }
    if sm == 90 {
        return matches!(ver, TileIrVersion::V13_3 | TileIrVersion::V13_4);
    }
    true
}

pub(super) const fn version_triple(ver: TileIrVersion) -> (u8, u8, u16) {
    match ver {
        TileIrVersion::V13_2 => (13, 2, 0),
        TileIrVersion::V13_3 => (13, 3, 0),
        TileIrVersion::V13_4 => (13, 4, 0),
    }
}
