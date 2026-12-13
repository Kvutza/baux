import BauxResearch.Foundation
import BauxResearch.Complexity.Normalize
import BauxResearch.Complexity.Search
import BauxResearch.Extraction.Native
import BauxResearch.Extraction.NativeTest
import BauxResearch.Extraction.Conversion
import BauxResearch.Extraction.LocalCoord
import BauxResearch.Generated.Optimizer.Funs
import BauxResearch.Representation.Blocks
import BauxResearch.Representation.Butterfly
import BauxResearch.Representation.PisaBound
import BauxResearch.Optimization.EnnCommit
import BauxResearch.Optimization.ManifoldEnn
import BauxResearch.Optimization.Reliability
import BauxResearch.Optimization.VariableMetric
import BauxResearch.Optimization.RiemannTrust
import BauxResearch.Optimization.SpatialSuboptimality
import BauxResearch.Optimization.SelfInteracting
import BauxResearch.Optimization.Residual
import BauxResearch.Optimization.TensorEm
import BauxResearch.Optimization.KernelBandit
import BauxResearch.Optimization.NoDim
import BauxResearch.Optimization.KronScreen
import BauxResearch.Optimization.SecantOnline
import BauxResearch.Optimization.LogCov
import BauxResearch.Optimization.ForwardCredit
import BauxResearch.Optimization.WakeFlow
import BauxResearch.Optimization.ForwardLimits
import BauxResearch.Optimization.BayesOp
import BauxResearch.Optimization.RidgeGap
import BauxResearch.Optimization.MetricPolar
import BauxResearch.Optimization.AffinePolar
import BauxResearch.Optimization.HyperFaml
import BauxResearch.Optimization.SublinearRmt
import BauxResearch.Complexity.Budget
import BauxResearch.Optimization.RelFaml
import BauxResearch.Optimization.StripPolar
import BauxResearch.Optimization.PolyPolar
import BauxResearch.Optimization.NatSpec
import BauxResearch.Optimization.VelMetric
import BauxResearch.Optimization.ChainTrust
import BauxResearch.Optimization.NatTemporal
import BauxResearch.Optimization.SketchFloor
import BauxResearch.Optimization.GaugePolar
import BauxResearch.Optimization.ScaleTransfer
import BauxResearch.Bench
import BauxResearch.Codegen.TensorIr
import BauxResearch.Semantics.FbtProgram
import BauxResearch.Semantics.Commit
import BauxResearch.Semantics.Dispatch
import BauxResearch.Semantics.Flow
import BauxResearch.Semantics.Synthesis
import BauxResearch.Semantics.Tile
import BauxResearch.Semantics.Kernel
import BauxResearch.Semantics.Autotune
import BauxResearch.Semantics.Partition
import BauxResearch.Semantics.Memory
import BauxResearch.Semantics.Arena
import BauxResearch.Semantics.Plan
import BauxResearch.Semantics.Geometry
import BauxResearch.Semantics.Enumeration
import BauxResearch.Semantics.Buffer
import BauxResearch.Semantics.Wave
import BauxResearch.Semantics.Float
import BauxResearch.Semantics.Gaussian
import BauxResearch.Semantics.Sampler
import BauxResearch.Semantics.ChaCha
import BauxResearch.Semantics.Sampling
import BauxResearch.Semantics.Index
import BauxResearch.Semantics.Pcg
import BauxResearch.Forward.LossGeometry
import BauxResearch.Forward.Encoder
import BauxResearch.Forward.Transport
import BauxResearch.Forward.Projective
import BauxResearch.Forward.Residual
import BauxResearch.Forward.SeedSensitivity
import BauxResearch.Forward.SinkhornRatio
import BauxResearch.Forward.MixingSensitivity
import BauxResearch.Forward.NormSensitivity
import BauxResearch.Forward.Attention
import BauxResearch.Forward.Experts
import BauxResearch.Forward.Mixing
import BauxResearch.Forward.Sensitivity
import BauxResearch.Forward.Regularity
import BauxResearch.Forward.Selection
import BauxResearch.Forward.SelectionCell
import BauxResearch.Forward.Multipole
import BauxResearch.Forward.LocalSensitivity
import BauxResearch.Forward.Clipping
import BauxResearch.Forward.Decoder
import BauxResearch.Forward.Program
import BauxResearch.Forward.Parameters
import BauxResearch.Forward.Work

/-!
# Mathematical reading convention

This comment applies to the imported baux formalization; it declares no Lean
notation.  Let `p` be the learned-parameter count, `Θₚ` the ideal real
parameter space, `θ ∈ Θₚ` a state, and `u ∈ Θₚ` a proposed update.  A descriptor
`d` belongs to its own space and is not an element of `Θₚ`.  Let `z` denote a
stored finite-precision state; the relation between `z` and `θ` requires the
particular precision contract, not an implicit identification.

For a population objective `f`, write `G_f(θ, θ′) = f(θ) - f(θ′)` for progress and
`R_f(θ; θ⋆) = f(θ) - f(θ⋆)` for simple regret relative to a proof-side
comparator.  A sampled loss, an ENN estimate, and `f` are different functions.
The symbol `θ⋆` is not information available to the optimizer.  Proposal laws,
commit rules, and cost measures must be identified in their own modules; a
shared glyph must not conceal different constructions or assumptions.

These symbols are a reading aid, not replacements for searchable Lean names.
Every mathematical abbreviation should expose, rather than erase, the
hypotheses on which a checked result depends.
-/
