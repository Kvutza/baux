//! Tile IR binary section encoders (strings, types, constants, debug, hints).

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{KernelSpec, Pattern};
use super::pool::{ConstPool, ModuleState, StringPool, TypePool, WireType};
use super::version::TileIrVersion;
use super::wire::{
    AttrTag, DEBUG_UNKNOWN, Section, TypeTag, align_pos, patch_u32, patch_u64, put_i32, put_i64,
    put_u32, put_u64, write_section, write_varint,
};

pub(super) fn write_strings(out: &mut Vec<u8>, pool: &StringPool) {
    if pool.list.is_empty() {
        return;
    }
    let mut w = Vec::new();
    write_varint(&mut w, pool.list.len() as u64);
    align_pos(&mut w, 4);
    let off_pos = w.len();
    for _ in 0..pool.list.len() {
        put_u32(&mut w, 0);
    }
    let mut running: u32 = 0;
    for (i, s) in pool.list.iter().enumerate() {
        patch_u32(&mut w, off_pos + i * 4, running);
        w.extend_from_slice(s.as_bytes());
        running += s.len() as u32;
    }
    write_section(out, Section::String, &w, 4);
}

fn write_i64s(w: &mut Vec<u8>, vals: &[i64]) {
    write_varint(w, vals.len() as u64);
    for &d in vals {
        put_i64(w, d);
    }
}

fn write_i32s(w: &mut Vec<u8>, vals: &[i32]) {
    write_varint(w, vals.len() as u64);
    for &d in vals {
        put_i32(w, d);
    }
}

fn encode_partview(ty: &WireType, pool: &TypePool, w: &mut Vec<u8>, ver: TileIrVersion) {
    let WireType::PartView {
        tile,
        elem,
        shape,
        strides,
        map,
        pad,
    } = ty
    else {
        return;
    };
    write_varint(w, TypeTag::PartitionView.code());
    if ver >= TileIrVersion::V13_3 {
        write_varint(w, u64::from(pad.is_some()));
    }
    write_i32s(w, tile);
    let tv = WireType::TensorView {
        elem: *elem,
        shape: shape.clone(),
        strides: strides.clone(),
    };
    write_varint(w, pool.lookup(&tv));
    write_i32s(w, map);
    if ver >= TileIrVersion::V13_3 {
        if let Some(p) = pad {
            w.push(*p);
        }
    } else {
        w.push(u8::from(pad.is_some()));
        if let Some(p) = pad {
            write_varint(w, u64::from(*p));
        }
    }
}

pub(super) fn encode_type(ty: &WireType, pool: &TypePool, w: &mut Vec<u8>, ver: TileIrVersion) {
    match ty {
        WireType::Scalar(tag) => write_varint(w, tag.code()),
        WireType::Ptr(elem) => {
            write_varint(w, TypeTag::Pointer.code());
            if ver >= TileIrVersion::V13_4 {
                write_varint(w, 0);
            }
            write_varint(w, pool.lookup(&WireType::Scalar(*elem)));
        }
        WireType::PtrTile(elem, shape) => {
            write_varint(w, TypeTag::Tile.code());
            write_varint(w, pool.lookup(&WireType::Ptr(*elem)));
            write_i64s(w, shape);
        }
        WireType::Tile(elem, shape) => {
            write_varint(w, TypeTag::Tile.code());
            write_varint(w, pool.lookup(&WireType::Scalar(*elem)));
            write_i64s(w, shape);
        }
        WireType::TensorView {
            elem,
            shape,
            strides,
        } => {
            write_varint(w, TypeTag::TensorView.code());
            if ver >= TileIrVersion::V13_4 {
                write_varint(w, 0);
            }
            write_varint(w, pool.lookup(&WireType::Scalar(*elem)));
            write_i64s(w, shape);
            write_i64s(w, strides);
        }
        WireType::PartView { .. } => encode_partview(ty, pool, w, ver),
        WireType::Func { inputs, results } => {
            write_varint(w, TypeTag::Func.code());
            write_varint(w, inputs.len() as u64);
            for inp in inputs {
                write_varint(w, pool.lookup(inp));
            }
            write_varint(w, results.len() as u64);
            for res in results {
                write_varint(w, pool.lookup(res));
            }
        }
        WireType::Token => write_varint(w, TypeTag::Token.code()),
    }
}

pub(super) fn write_types(out: &mut Vec<u8>, pool: &TypePool, ver: TileIrVersion) {
    if pool.list.is_empty() {
        return;
    }
    let mut w = Vec::new();
    write_varint(&mut w, pool.list.len() as u64);
    align_pos(&mut w, 4);
    let off_pos = w.len();
    for _ in 0..pool.list.len() {
        put_u32(&mut w, 0);
    }
    let mut running: u32 = 0;
    for (i, ty) in pool.list.iter().enumerate() {
        patch_u32(&mut w, off_pos + i * 4, running);
        let start = w.len();
        encode_type(ty, pool, &mut w, ver);
        running += (w.len() - start) as u32;
    }
    write_section(out, Section::Type, &w, 4);
}

pub(super) fn write_consts(out: &mut Vec<u8>, pool: &ConstPool) {
    if pool.entries.is_empty() {
        return;
    }
    let mut w = Vec::new();
    write_varint(&mut w, pool.entries.len() as u64);
    align_pos(&mut w, 8);
    let off_pos = w.len();
    for _ in 0..pool.entries.len() {
        put_u64(&mut w, 0);
    }
    let mut running: u64 = 0;
    for (i, entry) in pool.entries.iter().enumerate() {
        patch_u64(&mut w, off_pos + i * 8, running);
        w.extend_from_slice(entry);
        running += entry.len() as u64;
    }
    write_section(out, Section::Constant, &w, 8);
}

pub(super) fn write_debug(out: &mut Vec<u8>, per_fn: &[Vec<u64>]) {
    let mut w = Vec::new();
    write_varint(&mut w, per_fn.len() as u64);
    align_pos(&mut w, 4);
    let mut idx_off: u32 = 0;
    for ids in per_fn {
        put_u32(&mut w, idx_off);
        idx_off += ids.len() as u32;
    }
    write_varint(&mut w, idx_off as u64);
    align_pos(&mut w, 8);
    for ids in per_fn {
        for &id in ids {
            put_u64(&mut w, id);
        }
    }
    // Single Unknown (tag 0) attribute keeps decoders that reject empty
    // debug tables satisfied (`cutile-ir/src/bytecode/debug_info.rs`).
    write_varint(&mut w, 1);
    align_pos(&mut w, 4);
    put_u32(&mut w, 0);
    w.push(DEBUG_UNKNOWN);
    write_section(out, Section::Debug, &w, 8);
}

pub(super) fn write_hints(w: &mut Vec<u8>, state: &mut ModuleState, spec: &KernelSpec, sm: u32) {
    let cga: u64 = if sm >= 100
        && matches!(
            spec.pattern,
            Pattern::Gemm { .. } | Pattern::RaggedGemm { .. }
        ) {
        2
    } else {
        1
    };
    let occ = budget_occ(spec, sm);
    write_occ(w, state, sm, occ, cga);
}

/// Estimated per-CTA shared-memory footprint of an attention kernel: resident
/// `td x dt` operand tiles (Q + K/V double-buffered over `lat` async stages,
/// plus `dO` for pullbacks) and a `td x td` mask staging tile when masked.
fn est_smem(spec: &KernelSpec) -> Option<u32> {
    const TD: u32 = 32;
    const DT: u32 = 64;
    const LAT: u32 = 2;
    let (qb, tiles, masked) = match spec.pattern {
        Pattern::FlashAttn { mask, q_buf, .. } | Pattern::BlockSparseAttn { mask, q_buf, .. } => {
            (q_buf, 1 + 2 * LAT, mask.masked())
        }
        // Dense pulls (`sel == cnt`) pipeline K/V through `LAT` async stages and
        // stage the mask; selected-block pulls load unpipelined (`pull_io`).
        Pattern::SparseAttnPull {
            mask,
            q_buf,
            sel_buf,
            cnt_buf,
            ..
        } => {
            let dense = sel_buf == cnt_buf;
            let stages = if dense { LAT } else { 0 };
            (q_buf, 2 + 2 * stages, mask.masked() && dense)
        }
        _ => return None,
    };
    let elem = spec.bufs[qb].dtype.bytes();
    Some(tiles * TD * DT * elem + if masked { TD * TD * 4 } else { 0 })
}

/// Occupancy (CTAs/SM, `1..=2`) from the SM shared-memory budget
/// (`sm_sram`) divided by the kernel's estimated footprint; non-attention
/// kernels keep `1`.
fn budget_occ(spec: &KernelSpec, sm: u32) -> u64 {
    est_smem(spec).map_or(1, |b| {
        u64::from((super::super::tile::sm_sram(sm) / b.max(1)).clamp(1, 2))
    })
}

/// Write the function-level `OptimizationHints` dictionary (`occupancy` and,
/// when above one, `num_cta_in_cga`).
pub(super) fn write_occ(w: &mut Vec<u8>, state: &mut ModuleState, sm: u32, occ: u64, cga: u64) {
    let arch_key = format!("sm_{sm}");
    let arch_idx = state.strings.intern(&arch_key);
    let occ_idx = state.strings.intern("occupancy");
    let i32_ty = state.types.intern(&WireType::Scalar(TypeTag::I32));
    let mut entries = vec![(occ_idx, occ)];
    if cga > 1 && sm >= 90 {
        let cga_idx = state.strings.intern("num_cta_in_cga");
        entries.push((cga_idx, cga));
    }

    // Self-contained OptimizationHints attribute in Func section header.
    write_varint(w, AttrTag::OptHints.code());
    write_varint(w, 1);
    write_varint(w, arch_idx);
    write_varint(w, AttrTag::Dictionary.code());
    write_varint(w, entries.len() as u64);
    for (k_idx, val) in entries {
        write_varint(w, k_idx);
        write_varint(w, AttrTag::Integer.code());
        write_varint(w, i32_ty);
        write_varint(w, val);
    }
}

pub(super) fn write_loadhints(
    w: &mut Vec<u8>,
    state: &mut ModuleState,
    sm: u32,
    tma: bool,
    lat: u32,
) {
    let arch_key = format!("sm_{sm}");
    let arch_idx = state.strings.intern(&arch_key);
    let tma_idx = state.strings.intern("allow_tma");
    let lat_idx = state.strings.intern("latency");
    let i32_ty = state.types.intern(&WireType::Scalar(TypeTag::I32));
    let count: u64 = if lat > 0 { 2 } else { 1 };

    // Inline OptimizationHints attribute on LoadViewTko (omits OptHints tag).
    write_varint(w, 1);
    write_varint(w, arch_idx);
    write_varint(w, AttrTag::Dictionary.code());
    write_varint(w, count);
    write_varint(w, tma_idx);
    write_varint(w, AttrTag::Bool.code());
    w.push(u8::from(tma));
    if lat > 0 {
        write_varint(w, lat_idx);
        write_varint(w, AttrTag::Integer.code());
        write_varint(w, i32_ty);
        write_varint(w, lat.min(10) as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_budget() {
        let sched = super::super::super::uop::TileSchedule::default;
        let mut masked = super::super::super::ops::sparse_pull(true, sched());
        // Selected-block pulls (`sel != cnt`) load unpipelined: small footprint.
        assert_eq!(est_smem(&masked), Some(16 * 1024));
        assert_eq!(budget_occ(&masked, 89), 2);
        if let Pattern::SparseAttnPull {
            sel_buf, cnt_buf, ..
        } = &mut masked.pattern
        {
            *sel_buf = *cnt_buf;
        }
        assert_eq!(est_smem(&masked), Some(52 * 1024));
        assert_eq!(budget_occ(&masked, 89), 1);
        assert_eq!(budget_occ(&masked, 90), 2);
        let mut dense = super::super::super::ops::sparse_pull(false, sched());
        if let Pattern::SparseAttnPull {
            sel_buf, cnt_buf, ..
        } = &mut dense.pattern
        {
            *sel_buf = *cnt_buf;
        }
        assert_eq!(est_smem(&dense), Some(48 * 1024));
        let flash = super::super::super::ops::flash_attn(true, sched());
        assert!(est_smem(&flash).unwrap() <= 48 * 1024);
        for spec in [&dense, &flash] {
            assert_eq!(budget_occ(spec, 89), 2);
            assert_eq!(budget_occ(spec, 90), 2);
        }
        assert_eq!(budget_occ(&super::super::super::ops::axpby(), 89), 1);
    }
}
