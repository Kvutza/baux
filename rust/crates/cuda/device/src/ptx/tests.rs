use super::*;

fn f32_from_tf32(bits: u32) -> f32 {
    f32::from_bits(bits & 0xffff_e000)
}

#[test]
fn linear_tokens_are_zero_cost_and_move_only() {
    assert_eq!(core::mem::size_of::<InFlight>(), 0);
    assert_eq!(core::mem::size_of::<MmaTile>(), 16);
    assert_eq!(core::mem::align_of::<MmaTile>(), 4);
    unsafe {
        let addr = shared_addr(core::ptr::null());
        cp_async_cg_16(addr, core::ptr::null());
        let g0 = cp_async_commit();
        let g1 = cp_async_commit();
        g0.wait_group::<1>();
        g1.wait_all();
        assert_eq!(ldmatrix_x4(addr), [0; 4]);
        assert_eq!(ldmatrix_x2(addr), [0; 2]);
        assert_eq!(ldmatrix_x2_trans(addr), [0; 2]);
    }
}

#[test]
fn tf32_rna_rounding_matches_ptx_spec() {
    assert_eq!(cvt_tf32(0.0_f32), 0x0000_0000);
    assert_eq!(cvt_tf32(-0.0_f32), 0x8000_0000);
    assert_eq!(cvt_tf32(1.0_f32), 0x3f80_0000);
    assert_eq!(cvt_tf32(f32::INFINITY), 0x7f80_0000);
    assert_eq!(cvt_tf32(f32::NEG_INFINITY), 0xff80_0000);
    assert_eq!(cvt_tf32(f32::NAN), 0x7fc0_0000);
    // Exact half-ULP tie at bit 12 rounds away from zero for both signs.
    assert_eq!(cvt_tf32(f32::from_bits(0x3f80_1000)), 0x3f80_2000);
    assert_eq!(cvt_tf32(f32::from_bits(0xbf80_1000)), 0xbf80_2000);
    assert_eq!(cvt_tf32(f32::from_bits(0x3f80_0fff)), 0x3f80_0000);
    // Subnormals flush to signed zero.
    assert_eq!(cvt_tf32(f32::from_bits(0x0000_0001)), 0x0000_0000);
    assert_eq!(cvt_tf32(f32::from_bits(0x8000_0001)), 0x8000_0000);
    // Every normal f16 value is preserved with 0-ULP error in TF32.
    for bits in 0x0400_u16..0x7c00_u16 {
        let val = f16::from_bits(bits) as f32;
        assert_eq!(f32_from_tf32(cvt_tf32(val)).to_bits(), val.to_bits());
    }
}

#[test]
fn mma_tile_epilogue_and_host_fallback() {
    let tile = MmaTile::zero();
    let one = cvt_tf32(1.0);
    let two = cvt_tf32(2.0);
    let tile = unsafe { tile.mma_tf32([one, two, one, two], [one, two]) };
    let scaled = tile.epilogue(|v| v * 0.5 + 1.0).into_regs();
    assert_eq!(scaled, [2.5, 2.5, 4.0, 4.0]);

    let h_one = (1.0_f32 as f16).to_bits() as u32;
    let packed = h_one | (h_one << 16);
    let f16_tile = unsafe { MmaTile::zero().mma_f16([packed; 4], [packed; 2]) }.into_regs();
    assert_eq!(f16_tile, [4.0, 4.0, 4.0, 4.0]);

    let bf_one = u32::from(cvt_bf16(1.0));
    let bf_packed = bf_one | (bf_one << 16);
    let bf_tile = unsafe { MmaTile::zero().mma_bf16([bf_packed; 4], [bf_packed; 2]) }.into_regs();
    assert_eq!(bf_tile, [4.0, 4.0, 4.0, 4.0]);
    assert_eq!(bf16_to_f32(cvt_bf16(-3.5)), -3.5);
    assert_eq!(cvt_bf16(f32::NAN), 0x7fc0);
}

#[test]
fn warp_m16n8k8_tf32_fragment_map_matches_dense_gemm() {
    let mut a = [[0.0_f32; 8]; 16];
    let mut b = [[0.0_f32; 8]; 8];
    for (r, row) in a.iter_mut().enumerate() {
        for (k, cell) in row.iter_mut().enumerate() {
            *cell = ((r * 5 + k * 3) % 13) as f32 * 0.25 - 1.5;
        }
    }
    for (k, row) in b.iter_mut().enumerate() {
        for (n, cell) in row.iter_mut().enumerate() {
            *cell = ((k * 7 + n * 2) % 11) as f32 * 0.25 - 1.25;
        }
    }
    // Simulate all 32 warp lanes loading A and B per PTX m16n8k8.row.col spec.
    let mut a_frag = [[0_u32; 4]; 32];
    let mut b_frag = [[0_u32; 2]; 32];
    for lane in 0..32 {
        let g = lane >> 2;
        let t = lane & 3;
        a_frag[lane] = [
            cvt_tf32(a[g][t]),
            cvt_tf32(a[g + 8][t]),
            cvt_tf32(a[g][t + 4]),
            cvt_tf32(a[g + 8][t + 4]),
        ];
        b_frag[lane] = [cvt_tf32(b[t][g]), cvt_tf32(b[t + 4][g])];
    }
    // Verify warp-wide dot product reconstructs every C[r, c] exactly.
    let mut out = [[0.0_f32; 8]; 16];
    for lane in 0..32 {
        let g = lane >> 2;
        let t = lane & 3;
        for (j, &(r_off, c_off)) in [(0, 0), (0, 1), (8, 0), (8, 1)].iter().enumerate() {
            let r = g + r_off;
            let c = t * 2 + c_off;
            let mut sum = 0.0_f32;
            for k in 0..8 {
                let a_lane = (r & 7) * 4 + (k & 3);
                let a_reg = ((r >> 3) & 1) + ((k >> 2) << 1);
                let b_lane = c * 4 + (k & 3);
                let b_reg = k >> 2;
                sum += f32_from_tf32(a_frag[a_lane][a_reg]) * f32_from_tf32(b_frag[b_lane][b_reg]);
            }
            let _ = j;
            out[r][c] = sum;
        }
    }
    for r in 0..16 {
        for c in 0..8 {
            let expected: f32 = (0..8).map(|k| a[r][k] * b[k][c]).sum();
            assert!((out[r][c] - expected).abs() < 1e-6);
        }
    }
}
