//! Static buffer read/write effect signatures (`footprint`) and synthesized
//! kernel memory/grid contracts (`contract`) for [`KernelSpec`].

use alloc::vec::Vec;

use super::expr::expr_bufs;
use super::pattern::{MhcOp, Pattern};
use super::scalar::{Access, BufParam, DType, Dim};
use super::spec::KernelSpec;
use baux_semantics::kernel::{
    Access as KAccess, ArgKind, Contract, Elem, GridKind, Scale, Slot, Space,
};

fn core_io(spec: &KernelSpec, reads: &mut Vec<usize>, writes: &mut Vec<usize>) {
    match &spec.pattern {
        Pattern::Map { stores, .. } => {
            for (dst, e) in stores {
                expr_bufs(e, reads);
                writes.push(*dst);
            }
        }
        Pattern::RowReduce {
            map_in,
            out_buf,
            post,
            ..
        } => {
            expr_bufs(map_in, reads);
            writes.push(*out_buf);
            for (dst, e) in post {
                expr_bufs(e, reads);
                writes.push(*dst);
            }
        }
        Pattern::Gemm {
            accum,
            a_buf,
            b_buf,
            c_buf,
            epilogue,
            ..
        } => {
            reads.extend([*a_buf, *b_buf]);
            if *accum {
                reads.push(*c_buf);
            }
            if let Some(ep) = epilogue {
                expr_bufs(ep, reads);
            }
            writes.push(*c_buf);
        }
        Pattern::CsrAccum {
            dst_buf,
            uniq_buf,
            src_buf,
            off_buf,
            cnt_buf,
            rows_buf,
            ..
        } => {
            reads.extend([*dst_buf, *uniq_buf, *src_buf, *off_buf, *cnt_buf, *rows_buf]);
            writes.push(*dst_buf);
        }
        Pattern::FlashAttn {
            q_buf,
            k_buf,
            v_buf,
            out_buf,
            ..
        } => {
            reads.extend([*q_buf, *k_buf, *v_buf]);
            writes.push(*out_buf);
        }
        Pattern::RaggedGemm {
            accum,
            a_buf,
            b_buf,
            c_buf,
            off_buf,
            tok_buf,
            ..
        } => {
            reads.extend([*a_buf, *b_buf, *off_buf, *tok_buf]);
            if *accum {
                reads.push(*c_buf);
            }
            writes.push(*c_buf);
        }
        _ => extra_io(spec, reads, writes),
    }
}

fn extra_io(spec: &KernelSpec, reads: &mut Vec<usize>, writes: &mut Vec<usize>) {
    match &spec.pattern {
        Pattern::BlockSparseAttn {
            q_buf,
            k_buf,
            v_buf,
            sel_buf,
            cnt_buf,
            out_buf,
            ..
        } => {
            reads.extend([*q_buf, *k_buf, *v_buf, *sel_buf, *cnt_buf]);
            writes.push(*out_buf);
        }
        Pattern::AxisReduce {
            map_in, out_bufs, ..
        } => {
            for e in map_in {
                expr_bufs(e, reads);
            }
            writes.extend(out_bufs.iter().copied());
        }
        Pattern::SparseAttnPull {
            q_buf,
            k_buf,
            v_buf,
            do_buf,
            sel_buf,
            cnt_buf,
            dq_buf,
            dk_buf,
            dv_buf,
            ..
        } => {
            reads.extend([*q_buf, *k_buf, *v_buf, *do_buf, *sel_buf, *cnt_buf]);
            append_ro(spec, reads);
            writes.extend([*dq_buf, *dk_buf, *dv_buf]);
        }
        Pattern::SmallSpd {
            g_buf,
            q_buf,
            inv_buf,
            ..
        } => {
            reads.push(*g_buf);
            writes.extend([*q_buf, *inv_buf]);
        }
        Pattern::TopK {
            in_buf,
            val_buf,
            idx_buf,
            ..
        } => {
            reads.push(*in_buf);
            writes.extend([*val_buf, *idx_buf]);
        }
        Pattern::SegmentReduce {
            map_in,
            off_buf,
            out_buf,
            ..
        } => {
            expr_bufs(map_in, reads);
            reads.push(*off_buf);
            writes.push(*out_buf);
        }
        Pattern::Scan {
            a_buf,
            b_buf,
            h_buf,
            out_buf,
            ..
        } => {
            reads.extend([*a_buf, *b_buf, *h_buf]);
            writes.push(*out_buf);
        }
        _ => mhc_io(&spec.pattern, reads, writes),
    }
}

fn append_ro(spec: &KernelSpec, reads: &mut Vec<usize>) {
    for (idx, b) in spec.bufs.iter().enumerate() {
        if b.access == Access::Read && !reads.contains(&idx) {
            reads.push(idx);
        }
    }
}

fn mhc_io(pattern: &Pattern, reads: &mut Vec<usize>, writes: &mut Vec<usize>) {
    match pattern {
        Pattern::Sink4 { backward: true, .. } => {
            reads.extend([0, 1, 2, 3, 4]);
            writes.extend([5, 6]);
        }
        Pattern::Sink4 {
            backward: false, ..
        } => {
            reads.extend([0, 1]);
            writes.extend([2, 3, 4]);
        }
        Pattern::MhcUpd { op: MhcOp::Fwd, .. } => {
            reads.extend([0, 1, 2, 3]);
            writes.push(4);
        }
        Pattern::MhcUpd { op: MhcOp::Bwd, .. } => {
            reads.extend([0, 1, 2, 3, 4]);
            writes.extend([5, 6, 7, 8]);
        }
        Pattern::MhcUpd {
            op: MhcOp::Pull, ..
        } => {
            reads.extend([0, 1, 2, 3, 4, 5, 6]);
            writes.push(7);
        }
        _ => {}
    }
}

fn slot_of(b: &BufParam) -> Slot {
    Slot {
        name: b.name,
        elem: match b.dtype {
            DType::F32 => Elem::F32,
            DType::F16 => Elem::F16,
            DType::Bf16 => Elem::Bf16,
            DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => Elem::I8,
            DType::U32 | DType::I32 => Elem::U32,
        },
        scale: Scale::UNIT,
        access: match b.access {
            Access::Read => KAccess::Read,
            Access::Write => KAccess::WriteUnique,
            Access::ReadWrite => KAccess::ReadWriteUnique,
        },
        space: Space::Device,
    }
}

fn gemm_smem(spec: &KernelSpec) -> u32 {
    let sc = spec.schedule;
    let pad = sc.smem_pad;
    let eb = sc.stage_dtype.bytes();
    (sc.bm * (sc.bk + pad) + sc.bk * (sc.bn + pad)) * eb
}

fn core_grid(spec: &KernelSpec) -> (GridKind, u32) {
    let sc = spec.schedule;
    match &spec.pattern {
        Pattern::Map { .. } => (GridKind::Flat { tile: sc.threads }, 0),
        Pattern::RowReduce { .. } => (GridKind::Flat { tile: 1 }, (sc.threads / 32) * 4),
        Pattern::Gemm { .. } => (
            GridKind::Tile3D {
                bx: sc.bn,
                by: sc.bm,
            },
            if sc.use_tensorops { 0 } else { gemm_smem(spec) },
        ),
        Pattern::CsrAccum { .. } => (GridKind::Flat { tile: 1 }, 0),
        Pattern::FlashAttn { .. } => (
            GridKind::Flat { tile: 1 },
            sc.bm * sc.bn * sc.stage_dtype.bytes(),
        ),
        Pattern::RaggedGemm { .. } => (
            GridKind::Tile2D {
                bx: sc.bn,
                by: sc.bm,
            },
            gemm_smem(spec),
        ),
        _ => extra_grid(spec),
    }
}

fn topk_smem(k: Dim) -> u32 {
    // Compile-time bound when k is literal; symbolic k falls back
    // to one rank slot.
    match k {
        Dim::Lit(n) => (n + 1) * 8,
        Dim::Sym(_) | Dim::Var(_) => 8,
    }
}

fn extra_grid(spec: &KernelSpec) -> (GridKind, u32) {
    let sc = spec.schedule;
    match &spec.pattern {
        Pattern::BlockSparseAttn { .. } | Pattern::SparseAttnPull { .. } => (
            GridKind::Flat { tile: 1 },
            (sc.threads + sc.threads / 32) * 4,
        ),
        Pattern::AxisReduce { ops, .. } => (
            GridKind::Flat { tile: 1 },
            (sc.threads / 32) * 4 * (ops.len() as u32).max(1),
        ),
        Pattern::SmallSpd { .. } => (GridKind::Flat { tile: 1 }, 4 * 32 * 32 * 4 + 64),
        Pattern::Sink4 { .. } => (GridKind::Flat { tile: 1 }, 0),
        Pattern::MhcUpd { op, .. } => (
            GridKind::Flat { tile: 1 },
            if *op == MhcOp::Bwd { 128 } else { 0 },
        ),
        Pattern::TopK { k, .. } => (GridKind::Flat { tile: 1 }, topk_smem(*k)),
        Pattern::SegmentReduce { .. } | Pattern::Scan { .. } => {
            (GridKind::Flat { tile: 1 }, (sc.threads / 32) * 4)
        }
        _ => unreachable!(),
    }
}

impl KernelSpec {
    /// Static read/write buffer footprint (sorted, deduped): the effect
    /// signature of this kernel, used for fusion legality and plan barriers.
    /// Accumulating outputs (`accum`, `CsrAccum` dst) count as read+write.
    pub fn footprint(&self) -> (Vec<usize>, Vec<usize>) {
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        core_io(self, &mut reads, &mut writes);
        reads.sort_unstable();
        reads.dedup();
        writes.sort_unstable();
        writes.dedup();
        (reads, writes)
    }

    /// Synthesizes a `baux_semantics::kernel::Contract` automatically (zero
    /// hand-maintained contract tables; always deterministic & spill-audited).
    pub fn contract(&self) -> Contract {
        let slots: Vec<Slot> = self.bufs.iter().map(slot_of).collect();
        let (grid, smem) = core_grid(self);
        Contract {
            name: self.name,
            slots,
            arg: ArgKind::Gemm,
            threads: self.schedule.threads,
            smem,
            grid,
        }
    }
}
