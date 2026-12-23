use super::*;

#[test]
fn strided_views() {
    let v = ViewSpec::contiguous(&[8, 16, 4], 2).unwrap();
    assert!(v.is_contiguous());
    assert!(v.fits_i32());
    assert_eq!(v.byte_span(), Some((0, 8 * 16 * 4 * 2)));
    assert_eq!(v.elem_offset(&[2, 3, 1]), Some(2 * 64 + 3 * 4 + 1));

    let t = v.transpose(0, 1).unwrap();
    assert!(!t.is_contiguous());
    assert_eq!(t.elem_offset(&[3, 2, 1]), Some(2 * 64 + 3 * 4 + 1));

    let s = v.slice(0, 2, 3).unwrap();
    let r = s.reshape(&[3, 64]).unwrap();
    assert_eq!(r.elem_offset(&[1, 5]), Some(128 + 69));
    assert!(r.fits_in(8 * 16 * 4 * 2));

    // 1M context x 4096 exceeds i32 index -> late i64 promotion detected.
    let big = ViewSpec::contiguous(&[1_048_576, 4096], 2).unwrap();
    assert!(!big.fits_i32());
    assert_eq!(
        SpecBits::from_view(&ViewSpec::contiguous(&[1024, 1024], 2).unwrap(), 4),
        SpecBits::from_view(&ViewSpec::contiguous(&[4096, 4096], 2).unwrap(), 4),
    );
}

#[test]
fn disjoint_split() {
    let v = ViewSpec::contiguous(&[100, 64], 2).unwrap();
    let split = DisjointSplit::rows(v, 32).unwrap();
    assert_eq!(split.tiles, 4);
    assert_eq!(split.tile(3).unwrap().dims[0], 4);
    for a in 0..split.tiles {
        for b in 0..split.tiles {
            assert_eq!(split.disjoint(a, b), a != b);
        }
    }
    let bcast = ViewSpec::contiguous(&[1, 64], 2)
        .unwrap()
        .expand(0, 16)
        .unwrap();
    assert!(DisjointSplit::rows(bcast, 4).is_none());
}

#[test]
fn anchor_exact() {
    assert_eq!(anchor_size(1 << 29, 64, 1 << 30), 1 << 29);
    assert_eq!(anchor_size((1 << 29) + 1, 64, 1 << 30), 1 << 30);
    assert_eq!(anchor_size(17, 64, 4096), 64);
    assert_eq!(anchor_size(4096, 64, 1 << 20), 4096);
}

#[test]
fn barrier_arena() {
    // boep_em_q tiles: tg_q(4KB, 0..1), tg_k(4KB, 1..2), tg_v(6KB, 2..3),
    // tg_dq(6KB, 3..4) with workgroup barriers at steps 2 and 3.
    let spans = [
        LiveSpan::new(0, 4096, 0, 1),
        LiveSpan::new(1, 4096, 1, 2),
        LiveSpan::new(2, 6144, 2, 3),
        LiveSpan::new(3, 6144, 3, 4),
    ];
    // With barriers at steps 2 and 3, tg_q & tg_k are freed before tg_dq ->
    // fits strictly under Apple M4's 16 KB 2x-occupancy cliff!
    let plan = ArenaPlan::solve_shared(&spans, &[2, 3], 16);
    assert!(plan.verify(&spans));
    assert!(plan.compute_peak <= 16_384, "peak={}", plan.compute_peak);
    assert!(plan.reuse_ratio() > 1.25);

    // Without any barrier, CubeCL soundness forbids aliasing!
    let no_bar = ArenaPlan::solve_shared(&spans, &[], 16);
    assert_eq!(no_bar.compute_peak, 20_480);
}

#[test]
fn tlsf_copy() {
    let mb = 1024u64 * 1024;
    let spans = [
        LiveSpan::copy(0, 8 * mb, 0, 1),
        LiveSpan::new(1, 4 * mb, 1, 2),
        LiveSpan::new(2, 5 * mb, 2, 3),
        LiveSpan::new(3, 4 * mb, 3, 4),
        LiveSpan::new(4, 24 * mb, 4, 6),
        LiveSpan::new(5, 24 * mb, 5, 7),
        LiveSpan::new(6, 32 * mb, 7, 9),
        LiveSpan::new(7, 8 * mb, 8, 10),
    ];
    let plan = ArenaPlan::solve(&spans, ARENA_ALIGN);
    assert!(plan.verify(&spans));
    assert_eq!(plan.copy_peak, 8 * mb);
    assert!(
        plan.compute_peak < plan.raw_bytes - 8 * mb,
        "peak={}MB raw={}MB",
        plan.compute_peak / mb,
        plan.raw_bytes / mb
    );
    assert!(plan.reuse_ratio() > 1.15);

    // Sequential handoff (span 6 starts at step 8 right after span 5
    // closes):
    let seq = [
        LiveSpan::new(1, 4 * mb, 1, 2),
        LiveSpan::new(2, 5 * mb, 2, 3),
        LiveSpan::new(3, 4 * mb, 3, 4),
        LiveSpan::new(4, 24 * mb, 4, 6),
        LiveSpan::new(5, 24 * mb, 5, 7),
        LiveSpan::new(6, 32 * mb, 8, 9),
        LiveSpan::new(7, 8 * mb, 8, 10),
    ];
    let seq_plan = ArenaPlan::solve(&seq, ARENA_ALIGN);
    assert!(seq_plan.verify(&seq));
    assert!(
        seq_plan.compute_peak <= 52 * mb,
        "seq peak={}MB",
        seq_plan.compute_peak / mb
    );
    assert!(seq_plan.reuse_ratio() > 1.9);
}

#[test]
fn collective_lane() {
    let mb = 1024u64 * 1024;
    let c0 = LiveSpan::collective(0, 4 * mb, 0, 1);
    assert_eq!(c0.close_step(), 4);
    let spans = [
        c0,
        LiveSpan::collective(1, 4 * mb, 2, 3),
        LiveSpan::collective(2, 4 * mb, 4, 5),
        LiveSpan::copy(3, 2 * mb, 0, 1),
        LiveSpan::new(4, 3 * mb, 0, 1),
    ];
    let plan = ArenaPlan::solve_tlsf(&spans, ARENA_ALIGN);
    assert!(plan.verify_disjoint(&spans));
    assert_eq!(plan.collective_peak, 8 * mb);
    assert_eq!(plan.copy_peak, 2 * mb);
    assert_eq!(plan.compute_peak, 3 * mb);
    assert_eq!(plan.peak_bytes, 13 * mb);
    assert_eq!(plan.total_peak(), 13 * mb);
    assert_eq!(plan.slot_of(0).unwrap().lane, ArenaLane::Collective);
    assert_eq!(plan.offset_of(2), Some(0));
}

#[test]
fn block_layout() {
    let mib = 1024u64 * 1024;
    let numel = 3u64 * 1_048_576 * 64 * 2;
    assert_eq!(numel, 402_653_184);

    assert_eq!(BlockLayout::f32().total_bytes(numel), Some(1536 * mib));
    assert_eq!(BlockLayout::f16().total_bytes(numel), Some(768 * mib));
    assert_eq!(BlockLayout::fp8().total_bytes(numel), Some(384 * mib));

    let mx = BlockLayout::mx_fp4();
    assert_eq!(mx.data_bytes(numel), Some(192 * mib));
    assert_eq!(mx.scale_bytes(numel), Some(12 * mib));
    let mx_total = mx.total_bytes(numel).unwrap();
    assert_eq!(mx_total, 204 * mib);
    assert!(mx_total < 210 * mib);

    let nv = BlockLayout::nv_fp4();
    assert_eq!(nv.data_bytes(numel), Some(192 * mib));
    assert_eq!(nv.scale_bytes(numel), Some(24 * mib));
    assert_eq!(nv.total_bytes(numel), Some(216 * mib));

    assert_eq!(mx.data_bytes(33), Some(17));
    assert_eq!(mx.scale_bytes(33), Some(2));
    assert_eq!(mx.total_bytes(33), Some(19));
    assert_eq!(mx.total_bytes(0), Some(0));

    let zero_bits = BlockLayout {
        elem_bits: 0,
        group_size: 0,
        scale_bytes: 0,
    };
    assert_eq!(zero_bits.total_bytes(16), None);
    assert_eq!(BlockLayout::f32().total_bytes(u64::MAX), None);
}
