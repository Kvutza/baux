//! Tile-graph MSL emitters (`MetalTile` and `emit_metal`).
pub use super::metal::tile_emit::{MetalTile, emit_metal};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;
    use crate::uop::{DType, TileSchedule};
    use ::tiles::tile::{TileTarget, gemm_graph, lower_spec};

    #[test]
    fn test_tilelower() {
        let tgt = TileTarget::Metal4 {
            simdgroups: 8,
            sram_bytes: 32 * 1024,
        };
        let gemm = ops::bgemm_bf16(
            false,
            true,
            false,
            TileSchedule::metal4_tops(64, 64, 8, true),
        );
        let g = lower_spec(&gemm, &[("m", 128), ("n", 128), ("k", 128)], tgt)
            .unwrap()
            .expect("Gemm lowers to TileGraph");
        assert_eq!(g.name, "tile_gemm");
        let msl = emit_metal(&g, tgt, &[("m", 128), ("n", 128), ("k", 128)])
            .expect("TileGraph Gemm emits Metal 4 matmul2d");
        assert!(msl.msl.contains("matmul2d"));
        let flash = ops::flash_attn(true, TileSchedule::default());
        let fg = lower_spec(&flash, &[("head_dim", 64)], tgt)
            .unwrap()
            .expect("FlashAttn lowers to TileGraph");
        assert_eq!(fg.name, "tile_flash_attn");
        let fmsl = emit_metal(&fg, tgt, &[("seq_q", 64), ("heads", 4)])
            .expect("TileGraph FlashAttn emits Metal 4 MSL");
        assert!(fmsl.msl.contains("matmul2d"));
    }

    #[test]
    fn test_tilem4() {
        let m4_8 = TileTarget::Metal4 {
            simdgroups: 8,
            sram_bytes: 32 * 1024,
        };
        let g = gemm_graph(m4_8, 64, 64, 32, DType::F16, false, false);
        let mt = emit_metal(&g, m4_8, &[("m", 1024), ("n", 1024), ("k", 1024)]).unwrap();
        assert_eq!(mt.groups, [16, 16, 1]);
        assert_eq!(mt.threads, 256);
        assert_eq!(mt.smem_bytes, 0);
        assert!(mt.peak_regs <= 96);
        assert!(mt.msl.contains("matmul2d_descriptor(64, 64, 32"));
        assert!(mt.msl.contains("planar_snake"));
        assert!(mt.msl.contains("device half* a_gmem"));
    }
}
