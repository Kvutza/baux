use crate::{tile::*, uop::DType};
#[test]
fn test_flashgraph() {
    use crate::tileir::{TileIrVersion, decode_header, emit_tilegraph};

    let (n, d) = (32usize, 32usize);
    let scale = 0.25f32;
    let fill = |seed: usize| -> Vec<f32> {
        (0..n * d)
            .map(|i| (((i * 7 + seed * 13) % 17) as f32 - 8.0) * 0.1)
            .collect()
    };
    let (q, k, v) = (fill(1), fill(2), fill(3));
    for target in [TileTarget::metal_apple(), TileTarget::ada()] {
        let g = flash_graph(target, DType::F32, 32);
        let env = [("seq_kv", 32u32)];
        let out = eval_cpu(&g, &[q.clone(), k.clone(), v.clone()], &[scale], &env).unwrap();
        let mut want = vec![0.0f32; n * d];
        for i in 0..n {
            let s: Vec<f32> = (0..n)
                .map(|j| (0..d).map(|p| q[i * d + p] * k[j * d + p]).sum::<f32>() * scale)
                .collect();
            let mx = s.iter().copied().fold(f32::MIN, f32::max);
            let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
            let z: f32 = e.iter().sum();
            for p in 0..d {
                want[i * d + p] = (0..n).map(|j| e[j] * v[j * d + p]).sum::<f32>() / z;
            }
        }
        for (a, b) in out[3].iter().zip(&want) {
            assert!(a.is_finite() && (a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    let m4 = TileTarget::metal_apple();
    let mt =
        ::msl::tile::emit_metal(&flash_graph(m4, DType::F32, 32), m4, &[("seq_kv", 32)]).unwrap();
    assert!(mt.msl.contains("kernel void tile_flash_attn"));
    assert!(mt.smem_bytes <= m4.sram_limit() && mt.peak_regs <= 96);

    for sm in [89u32, 90] {
        let target = if sm == 89 {
            TileTarget::ada()
        } else {
            TileTarget::hopper()
        };
        let g = flash_graph(target, DType::F32, 32);
        let bin = emit_tilegraph(&g, target, sm, TileIrVersion::V13_3, &[("seq_kv", 32)]).unwrap();
        assert!(decode_header(&bin).is_ok());
        let sol = solve_layouts(&g, target).unwrap();
        let regs = reg_report(&g, target);
        let occ = target.max_occupancy(sol.shared_plan.total_bytes, regs.peak_regs);
        assert!((1..=2).contains(&occ));
    }
    assert_eq!(sm_sram(89), 99 * 1024);
    assert_eq!(sm_sram(90), 227 * 1024);
    assert_eq!(TileTarget::ada().max_occupancy(52 * 1024, 32), 1);
    assert_eq!(TileTarget::hopper().max_occupancy(52 * 1024, 32), 2);
    assert_eq!(TileTarget::ada().max_occupancy(0, 32), 2);
}
#[test]
fn test_tilepipe() {
    use crate::tileir::{TileIrVersion, decode_header, emit_tilegraph};

    // 1. Register-liveness gate catches 96-GPR overflow on Metal 4.
    let big_m4 = gemm_graph(
        TileTarget::metal_apple(),
        128,
        128,
        32,
        DType::F32,
        false,
        false,
    );
    assert!(check_regs(&big_m4, TileTarget::metal_apple()).is_err());

    // 2. Single GEMM TileGraph lowers to CPU, Metal 4 MSL, and CUDA TileIR binary.
    let mut g_gemm = gemm_graph(
        TileTarget::metal_apple(),
        32,
        32,
        32,
        DType::F32,
        false,
        false,
    );
    opt_graph(&mut g_gemm, TileTarget::metal_apple(), OptConfig::default()).unwrap();
    let a: Vec<f32> = (0..1024).map(|i| (i % 7) as f32 * 0.25).collect();
    let b: Vec<f32> = (0..1024).map(|i| ((i * 3) % 5) as f32 * 0.2).collect();
    let cpu_out = eval_cpu(&g_gemm, &[a.clone(), b.clone()], &[], &[("k", 32)]).unwrap();
    let mut ref_c = vec![0.0f32; 1024];
    for i in 0..32 {
        for j in 0..32 {
            for p in 0..32 {
                ref_c[i * 32 + j] += a[i * 32 + p] * b[p * 32 + j];
            }
        }
    }
    for i in 0..1024 {
        assert!((cpu_out[2][i] - ref_c[i]).abs() < 1e-4);
    }
    let m4_gemm =
        ::msl::tile::emit_metal(&g_gemm, TileTarget::metal_apple(), &[("k", 32)]).unwrap();
    assert!(m4_gemm.msl.contains("kernel void tile_gemm"));
    assert!(m4_gemm.peak_regs <= 96);

    let g_gemm_cu = gemm_graph(TileTarget::ada(), 32, 32, 32, DType::F32, false, false);
    let bin = emit_tilegraph(
        &g_gemm_cu,
        TileTarget::ada(),
        89,
        TileIrVersion::V13_3,
        &[("k", 32)],
    )
    .unwrap();
    let hdr = decode_header(&bin).unwrap();
    assert_eq!((hdr.major, hdr.minor), (13, 3));

    // 3. Shared opt_graph enables FA4 [ZHS+26] conditional rescaling + FMA exp2 and
    //    Colfax spare-SRAM de-aliasing on polar_graph.
    let mut g_flash = flash_graph(TileTarget::ada(), DType::Bf16, 64);
    let fa_cfg = OptConfig {
        contract: crate::uop::PrecisionContract {
            relax_fp: true,
            split_k: false,
        },
        ..OptConfig::default()
    };
    let frep = opt_graph(&mut g_flash, TileTarget::ada(), fa_cfg).unwrap();
    assert!(frep.cond_rescale && frep.partial_fma_exp2);
    assert_eq!(g_flash.hints.rescale_tau, Some(8.0));
    assert!(frep.ping_pong_loops >= 1);

    let mut g_pol = polar_graph(TileTarget::metal_apple(), 32, 2, DType::Bf16);
    let prep = opt_graph(&mut g_pol, TileTarget::metal_apple(), OptConfig::default()).unwrap();
    assert_eq!(prep.dealiased_unions, 1);
    let m4_pol = ::msl::tile::emit_metal(&g_pol, TileTarget::metal_apple(), &[]).unwrap();
    assert!(m4_pol.msl.contains("kernel void tile_polar_express"));
    let bin_pol = emit_tilegraph(&g_pol, TileTarget::ada(), 89, TileIrVersion::V13_3, &[]).unwrap();
    assert!(decode_header(&bin_pol).is_ok());

    // 4. Verify [ZHS+26] degree-3 minimax exp2_cubic accuracy on [0, 1).
    let mut max_rel = 0.0f32;
    for i in 0..1024 {
        let x = (i as f32) / 1024.0;
        let got = exp2_cubic(x);
        let want = semantics::real::Real::exp(x * core::f32::consts::LN_2);
        max_rel = max_rel.max(((got - want) / want).abs());
    }
    assert!(max_rel < 1e-4, "exp2_cubic max_rel={max_rel}");
}
