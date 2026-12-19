use alloc::vec;

use super::*;

#[test]
fn scale_exact() {
    assert_eq!(Scale::UNIT.factor(), 1.0);
    assert_eq!(Scale::PRESCALE.factor(), 16_384.0);
    assert_eq!(Scale::PRESCALE.inv().factor(), 1.0 / 16_384.0);
    assert_eq!(Scale::PRESCALE.mul(Scale::PRESCALE.inv()), Scale::UNIT);
}

fn slot_of(name: &'static str, elem: Elem, scale: Scale, access: Access) -> Slot {
    Slot {
        name,
        elem,
        scale,
        access,
        space: Space::Device,
    }
}

#[test]
fn graph_verify() {
    let caps = HardwareCaps::apple_gpu(10, 120, 32_768);
    let prod = Contract {
        name: "prod",
        slots: vec![
            slot_of("in", Elem::F16, Scale::UNIT, Access::Read),
            slot_of("out", Elem::F16, Scale::PRESCALE, Access::WriteUnique),
        ],
        arg: ArgKind::Gemm,
        threads: 256,
        smem: 0,
        grid: GridKind::Flat { tile: 128 },
    };
    let cons = Contract {
        name: "cons",
        slots: vec![
            slot_of("a", Elem::F16, Scale::PRESCALE, Access::Read),
            slot_of("c", Elem::F32, Scale::PRESCALE, Access::WriteUnique),
        ],
        arg: ArgKind::Gemm,
        threads: 128,
        smem: 0,
        grid: GridKind::Tile2D { bx: 64, by: 32 },
    };
    let g = PipeGraph {
        contracts: vec![prod, cons],
        edges: vec![PipeEdge {
            producer: 0,
            prod_slot: 1,
            consumer: 1,
            cons_slot: 0,
        }],
    };
    assert!(g.verify(caps).is_ok());
    assert_eq!(g.contracts[0].imm_mask(), (1 << 0) | (1 << 2));
    assert_eq!(g.contracts[1].imm_mask(), (1 << 0) | (1 << 2));

    let mut drift = g;
    drift.contracts[1].slots[0].scale = Scale::UNIT;
    assert_eq!(drift.verify(caps), Err("edge power-of-two scale mismatch"));
}
