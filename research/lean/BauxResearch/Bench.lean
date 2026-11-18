import BauxResearch.Bench.Template
import BauxResearch.Bench.Setups.ZeroTrans
import BauxResearch.Bench.Setups.MatrixSpec
import BauxResearch.Bench.Setups.KronAffine
import BauxResearch.Bench.Setups.DimSurf
import BauxResearch.Bench.Setups.KernelZo
import BauxResearch.Bench.Setups.ManifoldTr
import BauxResearch.Bench.Setups.OnlineEm
import BauxResearch.Bench.Setups.WakeReadout
import BauxResearch.Bench.Setups.GuardCtrl
import BauxResearch.Bench.Setups.BidiagGap
import BauxResearch.Bench.Setups.HyperRate
import BauxResearch.Bench.Setups.KaczDrift
import BauxResearch.Bench.Setups.MoreauProx
import BauxResearch.Bench.Setups.MetricGs
import BauxResearch.Bench.Setups.KaczVel
import BauxResearch.Bench.Setups.NewtonMuon
import BauxResearch.Bench.Setups.TiedAlias
import BauxResearch.Bench.Setups.AdaNs
import BauxResearch.Bench.Theorems.ZeroTrans
import BauxResearch.Bench.Theorems.MatrixSpec
import BauxResearch.Bench.Theorems.KronAffine
import BauxResearch.Bench.Theorems.DimSurf
import BauxResearch.Bench.Theorems.KernelZo
import BauxResearch.Bench.Theorems.ManifoldTr
import BauxResearch.Bench.Theorems.OnlineEm
import BauxResearch.Bench.Theorems.WakeReadout
import BauxResearch.Bench.Theorems.GuardCtrl
import BauxResearch.Bench.Theorems.BidiagGap
import BauxResearch.Bench.Theorems.HyperRate
import BauxResearch.Bench.Theorems.KaczDrift
import BauxResearch.Bench.Theorems.MoreauProx
import BauxResearch.Bench.Theorems.MetricGs
import BauxResearch.Bench.Theorems.KaczVel
import BauxResearch.Bench.Theorems.NewtonMuon
import BauxResearch.Bench.Theorems.TiedAlias
import BauxResearch.Bench.Theorems.AdaNs

/-!
# BAUX Sealed Optimization Benchmark Suite

Aggregates `Template`, all 19 sealed `Setups/*` (cryptographically hashed in
`research/extraction/bench_seals.toml`), and all 19 certified `Theorems/*`
modules spanning `Optimization/`, `Forward/`, and `Semantics/` frontiers
anchored to beating Backprop + Muon on `slowrun_gpt2_100m` (`10M` tokens).
Audited by `lake exe bench-audit`.
-/
