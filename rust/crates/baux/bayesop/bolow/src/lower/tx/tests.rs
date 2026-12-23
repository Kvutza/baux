use super::*;
use crate::lower::kacz::PullMode;
use crate::lower::opt_ops::OptMode;
use crate::lower::update::{EmbedKind, NormKind};

#[test]
fn test_presets() {
    let g_muon = OptPlan::muon_mhc().validate_mhc().expect("muon_mhc");
    assert_eq!(g_muon.tags(), ["polar", "polar", "adam", "adam"]);
    let g_poly = OptPlan::polypolar_mhc()
        .validate_mhc()
        .expect("polypolar_mhc");
    assert_eq!(
        g_poly.tags(),
        ["block_polar", "block_polar", "row_norm", "vec_norm"]
    );
    let g_mnd = OptPlan::mndpolar_mhc()
        .validate_mhc()
        .expect("mndpolar_mhc");
    assert_eq!(g_mnd.tags(), ["equil_polar", "equil_polar", "adam", "adam"]);
    let g_newt = OptPlan::newton_mhc().validate_mhc().expect("newton_mhc");
    assert_eq!(g_newt.tags(), ["nystrom_left", "col_scale", "adam", "adam"]);

    let g_dm = OptPlan::muon_dense().validate_dense().expect("muon_dense");
    assert_eq!(g_dm.trunk, OptMode::Polar);
    assert_eq!(g_dm.embed, EmbedKind::ColScale);
    assert_eq!(g_dm.norm, NormKind::Gated);

    let g_dp = OptPlan::polypolar_dense()
        .validate_dense()
        .expect("polypolar_dense");
    assert_eq!(g_dp.trunk, OptMode::BlockPolar);
    assert_eq!(g_dp.embed, EmbedKind::RowNorm);
    assert_eq!(g_dp.norm, NormKind::VecNorm);
}

#[test]
fn test_rejects() {
    let bad_exp = OptPlan::muon_mhc().with_groups(GroupTx::new(
        MatrixTx::newton_polar(),
        Some(MatrixTx::newton_polar()),
        EmbedTx::Adam,
        NormTx::Adam,
    ));
    assert!(bad_exp.validate_mhc().is_err());

    let missing_exp = OptPlan::muon_mhc().with_groups(GroupTx::new(
        MatrixTx::polar(),
        None,
        EmbedTx::Adam,
        NormTx::Adam,
    ));
    assert!(missing_exp.validate_mhc().is_err());

    let extra_exp = OptPlan::muon_dense().with_groups(GroupTx::new(
        MatrixTx::polar(),
        Some(MatrixTx::polar()),
        EmbedTx::polya(),
        NormTx::Gated,
    ));
    assert!(extra_exp.validate_dense().is_err());

    let bad_nat = OptPlan::muon_dense().with_credit(CreditTx::nat());
    assert!(bad_nat.validate_dense().is_err());

    let bad_cap = EmbedTx::TiedLmo { cap: 0.0 };
    assert!(bad_cap.validate().is_err());

    let bad_steps = MatrixTx::from_spectral(Spectral::Polar { steps: 6 });
    assert!(bad_steps.validate().is_err());

    let bad_colg = MatrixTx::col_gamma(0.05).with_metric(Metric::Bidiag { beta: 0.9 });
    assert!(bad_colg.validate().is_err());

    let bad_sec = MatrixTx::col_gamma(0.05).with_mom(Mom::secant(0.9, 0.25));
    assert!(bad_sec.validate().is_err());

    let bad_ada = MatrixTx::poly_polar().with_ada(Some(0.9));
    assert!(bad_ada.validate().is_err());
}

#[test]
fn test_credit() {
    assert_eq!(CreditTx::backprop().pull_mode(), PullMode::Backprop);
    assert_eq!(CreditTx::kacz().pull_mode(), PullMode::Kacz);
    assert_eq!(CreditTx::nat().pull_mode(), PullMode::Eki);
    assert!(
        CreditTx::Kacz {
            rows: 0,
            iters: 1,
            vel: 0.0,
            spd_steps: 12,
            ridge: 0.05,
            deflate: true,
        }
        .validate()
        .is_err()
    );
    assert!(
        CreditTx::Nat {
            rows: 32,
            iters: 1,
            ridge: 0.0,
        }
        .validate()
        .is_err()
    );
}

#[test]
fn test_matrix() {
    let all = [
        MatrixTx::polar(),
        MatrixTx::mnd_polar(),
        MatrixTx::mnd_diag(),
        MatrixTx::polya(),
        MatrixTx::kron_polar(),
        MatrixTx::kron_diag(),
        MatrixTx::newton_polar(),
        MatrixTx::rmt_polar(),
        MatrixTx::rel_faml(),
        MatrixTx::strip_polar(),
        MatrixTx::poly_polar(),
    ];
    for tx in all {
        tx.validate().expect("default matrix tx valid");
        let spec = tx.to_trunkspec(crate::lower::update::ExpertOpt::Match, None);
        assert_eq!(spec.mode, tx.mode());
    }
    assert!(!MatrixTx::newton_polar().supports_batched());
    assert!(!MatrixTx::kron_polar().supports_batched());
    assert!(!MatrixTx::kron_diag().supports_batched());
    assert!(MatrixTx::poly_polar().supports_batched());
    assert!(MatrixTx::mnd_polar().supports_batched());
}
