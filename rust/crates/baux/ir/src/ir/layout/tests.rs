use super::*;

#[test]
fn tiling_algebra() {
    let w = TiledLayout::wgmma();
    assert_eq!(
        w.registers_shape(&[128, 128]).unwrap(),
        vec![2, 16, 1, 1, 2, 1, 1, 1, 1, 1]
    );
    assert_eq!(w.vector_length(), 2);
    assert_eq!(w.lane_elems(&[128, 128]).unwrap(), 128);
    assert_eq!(
        w.from_regs(&[2, 16, 1, 1, 2, 1, 1, 1, 1, 1]).unwrap(),
        vec![128, 128]
    );
    // Round-trip tile/untile indices.
    let idx = w.tiling.tile_indices(&[73, 19]).unwrap();
    assert_eq!(w.tiling.untile_indices(&idx).unwrap(), vec![73, 19]);

    let m = TiledLayout::metal_tile();
    assert_eq!(m.lane_elems(&[32, 32]).unwrap(), 8);
    assert_eq!(m.lane_elems(&[64, 64]).unwrap(), 32);

    let b = TiledLayout::tcgen();
    assert_eq!(b.lane_elems(&[128, 128]).unwrap(), 128);
    assert!(TiledLayout::wgmma_row().fits_shape(&[64]));
    assert!(TiledLayout::metal_row().fits_shape(&[32]));
}

#[test]
fn snake_pullback() {
    // Serpentine planar_snake visits every (m, n) tile exactly once and
    // reverses on odd panels so adjacent tiles share an edge.
    let mut seen = Vec::new();
    for lin in 0..12u32 {
        seen.push(planar_snake(lin, 4, 3, false, 2));
    }
    assert_eq!(seen.len(), 12);
    // Panel 0 (m in 0..2): n ascends 0 -> 1 -> 2; Panel 1 (m in 2..4): n
    // descends 2 -> 1 -> 0.
    assert_eq!(seen[0], (0, 0));
    assert_eq!(seen[5], (1, 2));
    assert_eq!(seen[6], (2, 2));
    assert_eq!(seen[11], (3, 0));

    // BlockSpec pullback through transpose and broadcast + in-bounds proof.
    let spec = BlockSpec::new(vec![64, 128], vec![Some(0), Some(1)], MemorySpace::Global);
    assert!(spec.in_bounds(&[4096, 256]));
    assert!(!spec.in_bounds(&[4096, 300]));
    assert!(spec.is_invariant(2));
    assert!(!spec.is_invariant(1));
    let tr = spec.pull_transpose(&[1, 0]).unwrap();
    assert_eq!(tr.block_shape, vec![128, 64]);
    let bc = spec.pull_broadcast(1).unwrap();
    assert_eq!(bc.block_shape, vec![64, 1]);
    assert!(bc.is_invariant(1));
}

#[test]
fn union_arena() {
    let tree = SharedNode::Seq(vec![
        SharedNode::Union(vec![
            SharedNode::Seq(vec![
                SharedNode::Buffer {
                    name: "a_stage",
                    bytes: 16_384,
                    align: 128,
                },
                SharedNode::Buffer {
                    name: "b_stage",
                    bytes: 16_384,
                    align: 128,
                },
            ]),
            SharedNode::Buffer {
                name: "epilogue",
                bytes: 16_384,
                align: 128,
            },
        ]),
        SharedNode::Barrier {
            name: "stage_mbar",
            count: 4,
        },
    ]);
    let plan = SharedPlan::compile(&tree, 64 * 1024).unwrap();
    assert_eq!(plan.offset("a_stage"), Some(0));
    assert_eq!(plan.offset("epilogue"), Some(0));
    assert_eq!(plan.offset("b_stage"), Some(16_384));
    assert_eq!(plan.offset("stage_mbar"), Some(32_768));
    assert_eq!(plan.total_bytes, 32_800);
    // Exceeding hardware limit fails at compile time.
    assert!(SharedPlan::compile(&tree, 32 * 1024).is_err());
}
