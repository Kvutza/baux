//! Warp-group/warp role specialization and grid launch policies for
//! `baux::ir::tile`.

use super::super::uop::Dim;
pub(super) use super::TileTarget;

/// Warp-group / simdgroup role specialization with asymmetric register budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileRole {
    /// All threads participate uniformly (Apple Metal 4 default).
    Unified,
    /// Compute warp-groups with elevated register allocation (e.g. 232 regs).
    Compute { groups: u32, max_regs: u32 },
    /// Asynchronous TMA / copy warp-group with reduced register allocation
    /// (e.g. 40 regs).
    Transfer { groups: u32, max_regs: u32 },
    /// Dedicated epilogue / TMA-store warp-group (Blackwell 3-stage pipeline).
    Store { groups: u32, max_regs: u32 },
}

/// Fine-grained single-warp specialization role inside a warp-group
/// (`@plgpu.warp_map`), e.g. 1 TMA warp, 1 `tcgen05` MMA warp, and 4 store
/// warps on Blackwell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarpRole {
    Tma,
    Mma,
    Store,
}

/// Grid launch policy: standard tiled grid, persistent static-SM loop, or
/// hardware dynamic work-stealing grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridPolicy {
    /// Standard tiled grid over symbolic `(x, y, z)` extents.
    Tiled { x: Dim, y: Dim, z: Dim },
    /// Persistent kernel with fixed `sm_count` blocks looping over logical
    /// tiles.
    Persistent {
        sm_count: u32,
        m_dim: Dim,
        n_dim: Dim,
        group_m: u32,
        cluster_x: u32,
    },
    /// Hardware work-stealing dynamic grid (`clusterlaunchcontrol` on
    /// Blackwell, atomic work queue on Hopper) with serpentine `planar_snake`
    /// traversal.
    Dynamic {
        m_dim: Dim,
        n_dim: Dim,
        minor_m: bool,
        snake_w: u32,
        cluster_x: u32,
    },
}
