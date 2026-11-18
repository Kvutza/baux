use baux::semantics::optimizer::portfolio::{Allocation, RegionalLedger};

#[test]
fn independent_completion() {
    let ledger = RegionalLedger::new(&[0.0, 1.0], Allocation::LeastTrials).unwrap();
    let first_slot = ledger.allocate(1, &[true, true]).unwrap()[0].region;
    let (ledger, first) = ledger.issue(first_slot).unwrap();
    let second_slot = ledger.allocate(1, &[true, true]).unwrap()[0].region;
    let (ledger, second) = ledger.issue(second_slot).unwrap();
    assert!(ledger.allocate(1, &[true, true]).is_err());
    assert!(ledger.clone().complete(first, &[f64::NAN], 0.0).is_err());
    let ledger = ledger.complete(second, &[3.0], 3.0).unwrap();
    assert!(ledger.clone().complete(second, &[4.0], 4.0).is_err());
    let ledger = ledger.complete(first, &[2.0], 2.0).unwrap();
    assert_eq!(ledger.trials(), vec![1, 1]);
    assert_eq!(ledger.best_region(), (1, 3.0));
    let (ledger, _) = ledger.restart(0, 4.0).unwrap();
    assert_eq!(ledger.generation(0).unwrap(), 1);
    assert!(ledger.validate(first).is_err());
    let foreign = RegionalLedger::new(&[0.0], Allocation::LeastTrials).unwrap();
    assert!(foreign.validate(second).is_err());
}

#[test]
fn retired_completion() {
    let ledger = RegionalLedger::new(&[0.0], Allocation::LeastTrials).unwrap();
    let (ledger, ticket) = ledger.issue(0).unwrap();
    let ledger = ledger.retire(ticket).unwrap();
    assert!(ledger.validate(ticket).is_err());
    assert_eq!(ledger.trials(), vec![0]);
    let (ledger, fresh) = ledger.issue(0).unwrap();
    let ledger = ledger.complete(fresh, &[1.0], 1.0).unwrap();
    assert_eq!(ledger.trials(), vec![1]);
}

#[test]
fn resident_completion() {
    use baux::{
        TRLengthConfig,
        resident_metal::{ParamBlock, RegionalSearch, SearchState},
        trials::RoundConfig,
    };
    let state = |value| {
        SearchState::new(
            &[0x3e80; 17],
            value,
            0.0,
            vec![ParamBlock::new(1, 0, 17, 0.25, 1.0).unwrap()],
            3,
            1,
            TRLengthConfig::new(0.1, 0.001, 0.8),
        )
        .unwrap()
    };
    let search =
        RegionalSearch::new(vec![state(0.0), state(1.0)], Allocation::LeastTrials).unwrap();
    let mut config = RoundConfig::default();
    config.surrogate.neighbors = 1;
    let (search, first) = search.ask(12, config).unwrap();
    let (search, second) = search.ask(13, config).unwrap();
    assert_ne!(first.ticket().region.slot, second.ticket().region.slot);
    assert!(search.clone().tell(&first, f32::NAN, 0.0).is_err());
    assert!(search.buffer(&first).is_ok());
    let (search, dec) = search.tell(&second, 3.0, 0.0).unwrap();
    assert!(dec.accepted);
    let (search, dec) = search.tell(&first, 2.0, 0.0).unwrap();
    assert!(dec.accepted);
    assert!(search.clone().tell(&first, 2.0, 0.0).is_err());
    assert_eq!(search.best(), (1, 3.0));
    assert_eq!(search.trials(), vec![1, 1]);
    let search = search.restart(0, state(4.0)).unwrap();
    let (search, fresh) = search.ask_region(0, 14, config).unwrap();
    assert_eq!(fresh.ticket().region.generation, 1);
    assert!(search.buffer(&first).is_err());
    let (_search, dec) = search.tell(&fresh, 5.0, 0.0).unwrap();
    assert!(dec.accepted);
}
