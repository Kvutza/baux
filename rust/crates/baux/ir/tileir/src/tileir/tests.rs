//! Unit tests for Tile IR text emission, grid sizing, and bytecode roundtrips.

use alloc::vec;
use alloc::vec::Vec;

use super::super::ops;
use super::super::uop::{DType, Program, TileSchedule};
use super::decode::decode_header;
use super::emit::{emit_binprog, emit_bytecode};
use super::grid::tile_grid;
use super::text::emit_tileir;
use super::version::{TileIrVersion, supports_tileir};
use super::wire::{TILEIR_MAGIC, TileHeader};

#[test]
fn version_gate() {
    assert!(!supports_tileir(7, 5, TileIrVersion::V13_4));
    assert!(supports_tileir(8, 0, TileIrVersion::V13_2));
    // Hopper sm_90 strictly requires V13_3+ (cutile-ir/src/requirements.rs).
    assert!(!supports_tileir(9, 0, TileIrVersion::V13_2));
    assert!(supports_tileir(9, 0, TileIrVersion::V13_3));
    assert!(supports_tileir(10, 0, TileIrVersion::V13_2));
}

#[test]
fn b200_gemm() {
    let g = ops::bgemm(false, true, false, TileSchedule::default());
    let src = emit_tileir(&g, 100, TileIrVersion::V13_2).unwrap();
    assert!(src.contains("num_cta_in_cga = 2"));
    assert!(src.contains("max_divisibility = 16"));
    assert!(emit_tileir(&g, 90, TileIrVersion::V13_2).is_err());
    assert!(emit_tileir(&g, 90, TileIrVersion::V13_3).is_ok());

    // Expanded Pallas/Mosaic schedule attributes emit into CUDA Tile IR.
    let mut tuned = TileSchedule::default();
    tuned.bm = 128;
    tuned.bn = 256;
    tuned.bk = 64;
    tuned.stages = 4;
    tuned.epi_m = 64;
    tuned.epi_n = 64;
    tuned.collective = 2;
    tuned.minor_m = true;
    tuned.dynamic_grid = true;
    tuned.sched_barrier = true;
    tuned.compute_regs = 232;
    tuned.bwd_bm = 64;
    tuned.bwd_bn = 128;
    let tg = ops::bgemm(false, true, false, tuned);
    let tsrc = emit_tileir(&tg, 100, TileIrVersion::V13_4).unwrap();
    assert!(tsrc.contains("dynamic_sched = true"));
    assert!(tsrc.contains("sched_barrier = true"));
    assert!(tsrc.contains("compute_regs = 232"));
    assert!(tsrc.contains("stages = 4 : i32"));
    assert!(tsrc.contains("epi_tile = [64, 64]"));
    assert!(tsrc.contains("minor_m = true"));

    let sp = ops::sparse_pull(true, tuned);
    let ssrc = emit_tileir(&sp, 100, TileIrVersion::V13_4).unwrap();
    assert!(ssrc.contains("bwd_tile = [64, 128]"));
}

#[test]
fn bin_roundtrip() {
    let sched = TileSchedule::default();
    let named = vec![
        ops::bgemm(false, true, false, sched),
        ops::ragged_gemm(false, false, sched),
        ops::sparse_attn(true, sched),
        ops::sparse_pull(true, sched),
        ops::axis_stats(),
        ops::embed_gather(),
        ops::gemm_epilogue(sched),
    ];
    for spec in &named {
        // Hopper sm_90 must reject V13_2.
        assert!(emit_bytecode(spec, 90, TileIrVersion::V13_2).is_err());

        let b100 = emit_bytecode(spec, 100, TileIrVersion::V13_2).unwrap();
        assert_eq!(&b100[..8], &TILEIR_MAGIC);
        assert_eq!(b100.last().copied(), Some(0x00));
        let h100 = decode_header(&b100).unwrap();
        assert_eq!((h100.major, h100.minor, h100.tag), (13, 2, 0));
        assert!(h100.sections >= 4);

        let b90 = emit_bytecode(spec, 90, TileIrVersion::V13_3).unwrap();
        assert_eq!(&b90[..8], &TILEIR_MAGIC);
        assert_eq!(b90.last().copied(), Some(0x00));
        let h90 = decode_header(&b90).unwrap();
        assert_eq!((h90.major, h90.minor, h90.tag), (13, 3, 0));
        // V13_3 adds Section::Producer over V13_2.
        assert_eq!(h90.sections, h100.sections + 1);

        let b134 = emit_bytecode(spec, 100, TileIrVersion::V13_4).unwrap();
        let h134 = decode_header(&b134).unwrap();
        assert_eq!((h134.major, h134.minor, h134.tag), (13, 4, 0));
        assert_eq!(h134.sections, h90.sections);
    }

    // Full canonical library via both emit_bytecode and emit_binprog.
    let mut prog = Program::new("canonical");
    for spec in ops::canonical_ops() {
        let bc = emit_bytecode(&spec, 100, TileIrVersion::V13_2).unwrap();
        assert_eq!(&bc[..8], &TILEIR_MAGIC);
        assert_eq!(bc.last().copied(), Some(0x00));
        let hdr = decode_header(&bc).unwrap();
        assert_eq!((hdr.major, hdr.minor, hdr.tag), (13, 2, 0));
        assert!(hdr.sections >= 4);
        prog = prog.with_kernel(spec);
    }

    assert!(emit_binprog(&prog, 90, TileIrVersion::V13_2).is_err());

    let p100 = emit_binprog(&prog, 100, TileIrVersion::V13_2).unwrap();
    assert_eq!(&p100[..8], &TILEIR_MAGIC);
    assert_eq!(p100.last().copied(), Some(0x00));
    let hp100 = decode_header(&p100).unwrap();
    assert_eq!(
        hp100,
        TileHeader {
            major: 13,
            minor: 2,
            tag: 0,
            sections: 5,
        }
    );

    let p90 = emit_binprog(&prog, 90, TileIrVersion::V13_3).unwrap();
    assert_eq!(&p90[..8], &TILEIR_MAGIC);
    assert_eq!(p90.last().copied(), Some(0x00));
    let hp90 = decode_header(&p90).unwrap();
    assert_eq!(
        hp90,
        TileHeader {
            major: 13,
            minor: 3,
            tag: 0,
            sections: 6,
        }
    );
}

#[test]
fn bin_corrupt() {
    let g = ops::bgemm(false, true, false, TileSchedule::default());
    let good = emit_bytecode(&g, 100, TileIrVersion::V13_2).unwrap();
    assert!(decode_header(&good).is_ok());

    // Empty and truncated headers.
    assert!(decode_header(&[]).is_err());
    assert!(decode_header(&good[..7]).is_err());
    assert!(decode_header(&good[..11]).is_err());

    // Bad magic byte.
    let mut bad_magic = good.clone();
    bad_magic[1] = b'X';
    assert!(decode_header(&bad_magic).is_err());

    // Truncated sections (mid-stream and missing EndOfBytecode).
    assert!(decode_header(&good[..14]).is_err());
    assert!(decode_header(&good[..good.len() / 2]).is_err());
    assert!(decode_header(&good[..good.len() - 1]).is_err());

    // Trailing garbage after EndOfBytecode.
    let mut trailing = good.clone();
    trailing.push(0x00);
    assert!(decode_header(&trailing).is_err());

    // Unknown section id (0x7F).
    let mut bad_sec = Vec::new();
    bad_sec.extend_from_slice(&TILEIR_MAGIC);
    bad_sec.extend_from_slice(&[13, 2, 0, 0, 0x7F, 0x01, 0x00, 0x00]);
    assert!(decode_header(&bad_sec).is_err());

    // Bad alignment pad byte (0x00 instead of 0xCB).
    let mut bad_pad = Vec::new();
    bad_pad.extend_from_slice(&TILEIR_MAGIC);
    bad_pad.extend_from_slice(&[13, 2, 0, 0]);
    // Section::String (0x01) | align bit (0x80), len = 0, align = 4.
    // Header ends at offset 15 -> 1 pad byte needed to reach offset 16.
    bad_pad.extend_from_slice(&[0x81, 0x00, 0x04, 0x00, 0x00]);
    assert!(decode_header(&bad_pad).is_err());
}

#[test]
fn grid_shapes() {
    let def = TileSchedule::default();
    assert_eq!(
        tile_grid(&ops::axpby(), &[("m", 33), ("n", 130)]).unwrap(),
        (4, 1, 1)
    );
    assert_eq!(
        tile_grid(&ops::polya_step(), &[("m", 16), ("n", 64)]).unwrap(),
        (1, 1, 1)
    );
    assert_eq!(
        tile_grid(&ops::huber_loss(), &[("m", 17), ("n", 65)]).unwrap(),
        (4, 1, 1)
    );
    assert_eq!(
        tile_grid(&ops::lse_row(), &[("m", 24), ("n", 300)]).unwrap(),
        (24, 1, 1)
    );
    assert_eq!(
        tile_grid(&ops::rms_norm(), &[("m", 32), ("n", 512)]).unwrap(),
        (32, 1, 1)
    );
    assert_eq!(
        tile_grid(&ops::muon_norm(), &[("n", 1000)]).unwrap(),
        (1, 1, 1)
    );
    assert_eq!(
        tile_grid(
            &ops::axis_stats(),
            &[("outer", 5), ("reduce", 17), ("inner", 300)]
        )
        .unwrap(),
        (10, 1, 1)
    );
    let env_gemm = [("batch", 3), ("m", 65), ("n", 129), ("k", 40)];
    assert_eq!(
        tile_grid(&ops::bgemm(false, false, false, def), &env_gemm).unwrap(),
        (3, 3, 3)
    );
    let mut sw = def;
    sw.swizzle_log = 2;
    assert_eq!(
        tile_grid(&ops::bgemm(false, true, true, sw), &env_gemm).unwrap(),
        (9, 1, 3)
    );
    assert_eq!(
        tile_grid(
            &ops::gemm_epilogue(def),
            &[("batch", 2), ("m", 32), ("n", 64), ("k", 32)]
        )
        .unwrap(),
        (1, 1, 2)
    );
    assert_eq!(
        tile_grid(
            &ops::flash_attn(true, def),
            &[
                ("heads", 4),
                ("seq_q", 50),
                ("seq_kv", 100),
                ("head_dim", 64)
            ]
        )
        .unwrap(),
        (2, 4, 1)
    );
    assert!(tile_grid(&ops::axpby(), &[("m", 16)]).is_err());
}

#[test]
fn core_kernels() {
    let def = TileSchedule::default();
    let mut sw = def;
    sw.swizzle_log = 2;
    let mut f16_gemm = ops::bgemm(false, true, false, def);
    f16_gemm.bufs[0].dtype = DType::F16;
    f16_gemm.bufs[1].dtype = DType::F16;
    f16_gemm.bufs[2].dtype = DType::F16;

    let mut specs = vec![
        ops::axpby(),
        ops::polya_step(),
        ops::huber_loss(),
        ops::lse_row(),
        ops::rms_norm(),
        ops::muon_norm(),
        ops::axis_stats(),
        ops::ftu_half(),
        ops::bgemm_splitk(DType::Bf16, def),
        ops::splitk_sum(),
        ops::spd_tiny(def),
        ops::gemm_epilogue(def),
        ops::flash_attn(false, def),
        ops::flash_attn(true, def),
        ops::bgemm(false, true, false, sw),
        f16_gemm,
    ];
    for accum in [false, true] {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            specs.push(ops::bgemm(ta, tb, accum, def));
        }
    }

    for spec in &specs {
        for (sm, ver, want_secs) in [
            (80u32, TileIrVersion::V13_2, 5u32),
            (90u32, TileIrVersion::V13_3, 6u32),
            (100u32, TileIrVersion::V13_4, 6u32),
        ] {
            let bc = emit_bytecode(spec, sm, ver).unwrap();
            assert_eq!(&bc[..8], &TILEIR_MAGIC);
            assert_eq!(bc.last().copied(), Some(0x00));
            let hdr = decode_header(&bc).unwrap();
            assert_eq!(hdr.sections, want_secs, "{} sm_{sm}", spec.name);
        }
    }
}
