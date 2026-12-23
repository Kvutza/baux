#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Plan {
    Split,
    Fused,
    Tree,
    Tiled,
    Simd,
    Gram,
    Wide,
}

impl Plan {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Fused => "fused",
            Self::Tree => "tree",
            Self::Tiled => "tiled",
            Self::Simd => "simd",
            Self::Gram => "gram",
            Self::Wide => "wide",
        }
    }
}
