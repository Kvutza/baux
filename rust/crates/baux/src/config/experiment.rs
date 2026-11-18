use deser::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[deser(rename_all = "kebab-case")]
pub enum TrainingOptimizer {
    #[default]
    #[deser(alias = "resident-enn-v1")]
    Enn,
    /// Acquisition-free single-candidate (`K = 1`) ENN Bayesian optimization.
    #[deser(alias = "single-state-bo", alias = "operator-bo")]
    SingleBo,
    #[deser(alias = "muon-v1")]
    Muon,
    /// Variance-Adaptive Matrix-Equilibrated Muon (`Muon-VS`, arXiv:2601.14603
    /// + `MeqMuon` adaptive equilibration, arXiv:2609.35701).
    MuonVs,
    #[deser(alias = "adamw-v1")]
    Adamw,
}

impl TrainingOptimizer {
    pub const fn is_matrix(self) -> bool {
        matches!(self, Self::Muon | Self::MuonVs | Self::Adamw)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Enn => "enn",
            Self::SingleBo => "single-bo",
            Self::Muon => "muon",
            Self::MuonVs => "muon-vs",
            Self::Adamw => "adamw",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[deser(rename_all = "kebab-case")]
pub enum PretrainSelection {
    #[default]
    Enn,
    Random,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[deser(rename_all = "kebab-case")]
pub enum Dissimilarity {
    #[default]
    #[deser(rename = "euclidean")]
    Euclidean,
    #[deser(rename = "conformal")]
    Conformal,
    #[deser(rename = "hyperbolic")]
    Hyperbolic,
    #[deser(rename = "wasserstein", alias = "scale-transport")]
    Wasserstein,
}

/// Compatibility alias; non-Euclidean variants are symmetric dissimilarities
/// and do not satisfy the triangle inequality.
pub type DistanceMetric = Dissimilarity;

impl Dissimilarity {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Euclidean => "euclidean",
            Self::Conformal => "conformal",
            Self::Hyperbolic => "hyperbolic",
            Self::Wasserstein => "wasserstein",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[deser(rename_all = "kebab-case")]
pub enum ObjectiveReference {
    #[default]
    MovingIncumbent,
    FrozenInitial,
}

impl ObjectiveReference {
    pub const fn name(self) -> &'static str {
        match self {
            Self::MovingIncumbent => "moving-incumbent",
            Self::FrozenInitial => "frozen-initial",
        }
    }
}
