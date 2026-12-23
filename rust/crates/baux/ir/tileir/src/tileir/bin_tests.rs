//! Unit tests for binary Tile IR wire codecs, type pools, and `For` debug info.

use alloc::vec;
use alloc::vec::Vec;

use super::super::ops;
use super::super::uop::{DType, ReduceOp};
use super::decode::decode_header;
use super::emit::emit_bytecode;
use super::pool::{ModuleState, TypePool, WireType};
use super::section::encode_type;
use super::version::TileIrVersion;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

#[test]
fn bin_varint() {
    let mut buf = Vec::new();
    for v in [0u64, 1, 127, 128, 300, 16384, u32::MAX as u64, u64::MAX] {
        buf.clear();
        wire::write_varint(&mut buf, v);
        let mut pos = 0;
        assert_eq!(wire::read_varint(&buf, &mut pos).unwrap(), v);
        assert_eq!(pos, buf.len());
    }

    buf.clear();
    wire::write_svarint(&mut buf, -1);
    assert_eq!(buf, [0x01]);
    buf.clear();
    wire::write_svarint(&mut buf, 1);
    assert_eq!(buf, [0x02]);

    buf.clear();
    buf.push(0x01);
    wire::align_pos(&mut buf, 4);
    assert_eq!(
        buf,
        [0x01, wire::ALIGN_BYTE, wire::ALIGN_BYTE, wire::ALIGN_BYTE]
    );
}

#[test]
fn part_pad() {
    for ver in [
        TileIrVersion::V13_2,
        TileIrVersion::V13_3,
        TileIrVersion::V13_4,
    ] {
        let mut pool = TypePool::new();
        let pv_z = WireType::PartView {
            tile: vec![16, 64],
            elem: TypeTag::F32,
            shape: vec![wire::DYNAMIC_DIM, wire::DYNAMIC_DIM],
            strides: vec![wire::DYNAMIC_DIM, 1],
            map: vec![0, 1],
            pad: Some(wire::PAD_ZERO),
        };
        let pv_n = WireType::PartView {
            tile: vec![16, 64],
            elem: TypeTag::F32,
            shape: vec![wire::DYNAMIC_DIM, wire::DYNAMIC_DIM],
            strides: vec![wire::DYNAMIC_DIM, 1],
            map: vec![0, 1],
            pad: None,
        };
        pool.intern(&pv_z);
        pool.intern(&pv_n);
        let mut bz = Vec::new();
        let mut bn = Vec::new();
        encode_type(&pv_z, &pool, &mut bz, ver);
        encode_type(&pv_n, &pool, &mut bn, ver);
        assert_eq!(bz[0], TypeTag::PartitionView.code() as u8);
        assert_eq!(bn[0], TypeTag::PartitionView.code() as u8);
        if ver >= TileIrVersion::V13_3 {
            assert_eq!(bz[1], 1);
            assert_eq!(bn[1], 0);
            assert_eq!(bz.last().copied(), Some(wire::PAD_ZERO));
            assert_eq!(bz.len(), bn.len() + 1);
        } else {
            assert_eq!(bz[bz.len() - 2..], [1, wire::PAD_ZERO]);
            assert_eq!(bn.last().copied(), Some(0));
            assert_eq!(bz.len(), bn.len() + 1);
        }
    }
}

#[test]
fn for_debug() {
    let mut state = ModuleState::new(TileIrVersion::V13_3);
    let _ = state.begin_fn();
    let mut bw = BodyWriter::new(&mut state, 1, 100, 1);
    let lb = bw.const_i32(0);
    let ub = bw.const_i32(4);
    let step = bw.const_i32(1);
    let init = bw.splat_f32(0.0, &[16]);
    let ty = WireType::Tile(TypeTag::F32, vec![16]);
    let before_val = bw.next_val;
    let out = bw.emit_for(lb, ub, step, &[(init, ty.clone())], |w, _iv, iter| {
        let red = w.emit_reduce(iter[0], 0, &[], ReduceOp::Sum, DType::F32);
        let b = w.bcast_scalar(red, TypeTag::F32, &[16]);
        let next = w.emit_binf(Opcode::AddF, iter[0], b, &ty);
        vec![next]
    });
    assert_eq!(out, vec![before_val]);
    assert_eq!(bw.next_val, before_val + 1);
    // Debug entries: 1 fn + 3 const_i32 + (const_f32 + reshape + bcast) +
    // 1 For + (1 Reduce + 2 combiner ops) + (reshape + bcast) + AddF +
    // Continue = 15.
    assert_eq!(state.debug[0].len(), 15);
}

#[test]
fn segment_bin() {
    let spec = ops::segment_reduce(ReduceOp::Sum);
    let bc = emit_bytecode(&spec, 100, TileIrVersion::V13_2).unwrap();
    assert_eq!(&bc[..8], &wire::TILEIR_MAGIC);
    assert_eq!(bc.last().copied(), Some(0x00));
    let hdr = decode_header(&bc).unwrap();
    assert_eq!((hdr.major, hdr.minor, hdr.tag), (13, 2, 0));
    assert!(hdr.sections >= 4);
    assert!(bc.len() > 256);
}

#[test]
fn scan_bin() {
    let spec = ops::scan_lin();
    let bc = emit_bytecode(&spec, 100, TileIrVersion::V13_2).unwrap();
    assert_eq!(&bc[..8], &wire::TILEIR_MAGIC);
    assert_eq!(bc.last().copied(), Some(0x00));
    let hdr = decode_header(&bc).unwrap();
    assert_eq!((hdr.major, hdr.minor, hdr.tag), (13, 2, 0));
    assert!(hdr.sections >= 4);
    assert!(bc.len() > 256);
}
