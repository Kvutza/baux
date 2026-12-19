//! Backend-agnostic FBIP control flow for mHC-4 hyper-connection layers.
//!
//! Mirrors [`crate::muon::exec::MuonExec`]: Metal 4 (`fbt`) and CUDA (`cuda`)
//! adapters implement [`MhcExec`] as thin launchers, while [`forward_layer`]
//! fixes the residual mix -> attention/MoE -> combine -> update order once so
//! both backends monomorphize to the same dispatch sequence with zero
//! allocation, zero `dyn Trait`, and zero `&mut self`.

/// Hyper-connection site within one transformer block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MhcSite {
    Attn,
    Moe,
}

/// Logical dimensions shared across Metal 4 and CUDA mHC-4 launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunShape {
    pub rows: u32,
    pub width: u32,
    pub vocab: u32,
    pub patch: u32,
    pub seq: u32,
}

/// Static-dispatch FBIP kernel launches for one mHC-4 forward/objective pass.
pub trait MhcExec: Sized {
    type Weights;
    type Err;

    /// Buffer-visibility barrier between dependent launches (no-op on CUDA
    /// streams).
    #[must_use]
    fn fence(self) -> Self {
        self
    }

    fn embed(self, w: &Self::Weights, s: RunShape) -> Result<Self, Self::Err>;
    fn replicate(self, s: RunShape) -> Result<Self, Self::Err>;
    fn mhc_mix(self, layer: u32, site: MhcSite, w: &Self::Weights) -> Result<Self, Self::Err>;
    fn mhc_step(self, layer: u32, site: MhcSite) -> Result<Self, Self::Err>;
    fn attn_qkv(self, layer: u32, w: &Self::Weights) -> Result<Self, Self::Err>;
    fn attn_rope(self, s: RunShape) -> Result<Self, Self::Err>;
    fn pisa_tree(self, ordinal: u32, s: RunShape) -> Result<Self, Self::Err>;
    fn pisa_attn(self, layer: u32, w: &Self::Weights, s: RunShape) -> Result<Self, Self::Err>;
    fn moe_route(self, layer: u32, w: &Self::Weights) -> Result<Self, Self::Err>;
    fn moe_ffn(self, layer: u32, w: &Self::Weights) -> Result<Self, Self::Err>;
    fn moe_join(self, layer: u32) -> Result<Self, Self::Err>;
    fn mhc_final(self, w: &Self::Weights) -> Result<Self, Self::Err>;
    fn read_loss(self, w: &Self::Weights, s: RunShape) -> Result<Self, Self::Err>;
    fn read_toks(self, w: &Self::Weights, temp: f32, seed: u64) -> Result<Self, Self::Err>;
    fn pair_save(self) -> Result<Self, Self::Err>;
    fn pair_diff(self, tokens: u32, paired: bool) -> Result<Self, Self::Err>;
}

/// Shared FBIP dispatch sequence for one mHC-4 transformer block
/// (attention sub-layer followed by routed MoE sub-layer).
pub fn forward_layer<E: MhcExec>(
    e: E,
    layer: u32,
    w: &E::Weights,
    s: RunShape,
    ordinal: u32,
) -> Result<E, E::Err> {
    e.mhc_mix(layer, MhcSite::Attn, w)?
        .fence()
        .attn_qkv(layer, w)?
        .fence()
        .attn_rope(s)?
        .fence()
        .pisa_tree(ordinal, s)?
        .fence()
        .pisa_attn(layer, w, s)?
        .fence()
        .mhc_step(layer, MhcSite::Attn)?
        .fence()
        .mhc_mix(layer, MhcSite::Moe, w)?
        .fence()
        .moe_route(layer, w)?
        .fence()
        .moe_ffn(layer, w)?
        .fence()
        .moe_join(layer)?
        .fence()
        .mhc_step(layer, MhcSite::Moe)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Trace(Vec<&'static str>);

    impl MhcExec for Trace {
        type Weights = ();
        type Err = ();

        fn embed(mut self, _: &(), _: RunShape) -> Result<Self, ()> {
            self.0.push("embed");
            Ok(self)
        }
        fn replicate(mut self, _: RunShape) -> Result<Self, ()> {
            self.0.push("replicate");
            Ok(self)
        }
        fn mhc_mix(mut self, _: u32, site: MhcSite, _: &()) -> Result<Self, ()> {
            self.0.push(match site {
                MhcSite::Attn => "mix_attn",
                MhcSite::Moe => "mix_moe",
            });
            Ok(self)
        }
        fn mhc_step(mut self, _: u32, site: MhcSite) -> Result<Self, ()> {
            self.0.push(match site {
                MhcSite::Attn => "step_attn",
                MhcSite::Moe => "step_moe",
            });
            Ok(self)
        }
        fn attn_qkv(mut self, _: u32, _: &()) -> Result<Self, ()> {
            self.0.push("qkv");
            Ok(self)
        }
        fn attn_rope(mut self, _: RunShape) -> Result<Self, ()> {
            self.0.push("rope");
            Ok(self)
        }
        fn pisa_tree(mut self, _: u32, _: RunShape) -> Result<Self, ()> {
            self.0.push("tree");
            Ok(self)
        }
        fn pisa_attn(mut self, _: u32, _: &(), _: RunShape) -> Result<Self, ()> {
            self.0.push("pisa");
            Ok(self)
        }
        fn moe_route(mut self, _: u32, _: &()) -> Result<Self, ()> {
            self.0.push("route");
            Ok(self)
        }
        fn moe_ffn(mut self, _: u32, _: &()) -> Result<Self, ()> {
            self.0.push("ffn");
            Ok(self)
        }
        fn moe_join(mut self, _: u32) -> Result<Self, ()> {
            self.0.push("join");
            Ok(self)
        }
        fn mhc_final(mut self, _: &()) -> Result<Self, ()> {
            self.0.push("final");
            Ok(self)
        }
        fn read_loss(mut self, _: &(), _: RunShape) -> Result<Self, ()> {
            self.0.push("loss");
            Ok(self)
        }
        fn read_toks(mut self, _: &(), _: f32, _: u64) -> Result<Self, ()> {
            self.0.push("toks");
            Ok(self)
        }
        fn pair_save(mut self) -> Result<Self, ()> {
            self.0.push("save");
            Ok(self)
        }
        fn pair_diff(mut self, _: u32, _: bool) -> Result<Self, ()> {
            self.0.push("diff");
            Ok(self)
        }
    }

    #[test]
    fn test_mhclayer() {
        let shape = RunShape {
            rows: 8,
            width: 64,
            vocab: 256,
            patch: 64,
            seq: 8,
        };
        let out = forward_layer(Trace(Vec::new()), 0, &(), shape, 0).unwrap();
        assert_eq!(
            out.0,
            vec![
                "mix_attn",
                "qkv",
                "rope",
                "tree",
                "pisa",
                "step_attn",
                "mix_moe",
                "route",
                "ffn",
                "join",
                "step_moe",
            ]
        );
    }
}
