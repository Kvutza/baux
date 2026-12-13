use super::*;

#[test]
fn scale_exact() {
    assert_eq!(Scale::UNIT.factor(), 1.0);
    assert_eq!(Scale::PRESCALE.factor(), 16_384.0);
    assert_eq!(Scale::PRESCALE.inv().factor(), 1.0 / 16_384.0);
    assert_eq!(Scale::PRESCALE.mul(Scale::PRESCALE.inv()), Scale::UNIT);
}

#[test]
fn readout_verify() {
    let m4 = HardwareCaps::apple_gpu(10, 120, 32_768);
    let h16 = readout_contracts((64, 128, 8), (32, 128, 4), (64, 64, 4), true);
    let bf16 = readout_contracts((64, 64, 4), (64, 64, 4), (64, 64, 4), false);
    assert!(h16.verify(m4).is_ok());
    assert!(bf16.verify(m4).is_ok());
    assert!(SolverContracts::new(32, 64, 4).verify(m4).is_ok());
    assert!(BeliefContracts::new(32, 64, 4, true).verify(m4).is_ok());
    assert!(
        DenseContracts::new((32, 64, 4), (32, 128, 4), (64, 64, 4), true)
            .verify(m4)
            .is_ok()
    );
    assert!(RoutedContracts::new().verify(m4).is_ok());
    assert_eq!(h16.contracts[0].imm_mask(), (1 << 0) | (1 << 2));
    assert_eq!(h16.contracts[1].imm_mask(), (1 << 0) | (1 << 1) | (1 << 3));
    assert_eq!(h16.contracts[2].imm_mask(), (1 << 0) | (1 << 1) | (1 << 4));
    assert_eq!(h16.contracts[3].imm_mask(), (1 << 0) | (1 << 1) | (1 << 4));
    assert_eq!(h16.contracts[4].slots[2].scale, Scale::PRESCALE);
}

#[test]
fn scale_drift() {
    let mut g = readout_contracts((64, 128, 8), (32, 128, 4), (64, 64, 4), true);
    g.contracts[6].slots[1].scale = Scale::UNIT;
    assert_eq!(
        g.verify(HardwareCaps::apple_gpu(10, 120, 32_768)),
        Err("edge power-of-two scale mismatch")
    );
}
