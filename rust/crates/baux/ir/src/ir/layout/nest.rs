//! Categorical flat-layout and `Nest`-morphism algebra (`[CSV26]`).
//!
//! Rust mirror of `research/lean/BauxResearch/Semantics/NestLayout.lean`,
//! implementing flat layouts, colexicographic evaluation, adjacent-mode
//! coalesce, `Nest`-morphism composition, and complement (`arXiv:2601.05972`),
//! plus FlexAttention block-mask tile classification (`Empty`/`Partial`/`Full`)
//! shared across `ir/cpu`, `ir/metal`, and `ir/tileir`.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::AttnMask;

/// Flat layout `L = shape : stride` (`[CSV26]`, Definition 2.1.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatLayout {
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
}

impl FlatLayout {
    /// Construct a validated flat layout (all modes `> 0`, matching ranks).
    pub fn new(shape: Vec<usize>, stride: Vec<usize>) -> Option<Self> {
        if shape.len() != stride.len() || shape.iter().any(|&s| s == 0) {
            return None;
        }
        Some(Self { shape, stride })
    }

    /// Canonical column-major layout `S : (1, s_0, s_0*s_1, ...)` (`[CSV26]`).
    pub fn col_major(shape: Vec<usize>) -> Option<Self> {
        if shape.iter().any(|&s| s == 0) {
            return None;
        }
        let mut stride = Vec::with_capacity(shape.len());
        let mut acc = 1usize;
        for &s in &shape {
            stride.push(acc);
            acc = acc.checked_mul(s)?;
        }
        Some(Self { shape, stride })
    }

    /// Total logical size `∏ s_i`.
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// Colexicographic evaluation `L(idx)` (`[CSV26]`, Definition 2.1.4).
    pub fn eval(&self, mut idx: usize) -> usize {
        let mut off = 0usize;
        for (&s, &d) in self.shape.iter().zip(self.stride.iter()) {
            off += (idx % s) * d;
            idx /= s;
        }
        off
    }

    /// Coalesce adjacent modes `(s0, s1) : (d, s0 * d)` into `(s0 * s1) : d`
    /// (`[CSV26]`, Proposition 2.4.1 / `NestLayout.eval_coal`).
    pub fn coalesce(&self) -> Self {
        let mut sh: Vec<usize> = Vec::with_capacity(self.shape.len());
        let mut st: Vec<usize> = Vec::with_capacity(self.stride.len());
        for (&s, &d) in self.shape.iter().zip(self.stride.iter()) {
            if s == 1 {
                continue;
            }
            if let (Some(ps), Some(pd)) = (sh.last_mut(), st.last_mut())
                && *pd * *ps == d
            {
                *ps *= s;
                continue;
            }
            sh.push(s);
            st.push(d);
        }
        if sh.is_empty() {
            sh.push(1);
            st.push(0);
        }
        Self {
            shape: sh,
            stride: st,
        }
    }
}

/// Prefix product `∏_{k < j} T_k` of target shape `T`.
pub fn prefix_prod(shape: &[usize], j: usize) -> usize {
    shape.iter().take(j).product()
}

/// Flat morphism `f : src -> dst` in `Nest` (`[CSV26]`, Chapter 3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TupleMorph {
    pub src: Vec<usize>,
    pub dst: Vec<usize>,
    pub map: Vec<Option<usize>>,
}

impl TupleMorph {
    /// Construct a validated `Nest`-morphism (`src[i] == dst[j]` when mapped).
    pub fn new(src: Vec<usize>, dst: Vec<usize>, map: Vec<Option<usize>>) -> Option<Self> {
        if src.len() != map.len() || src.iter().any(|&s| s == 0) || dst.iter().any(|&t| t == 0) {
            return None;
        }
        for (i, &opt) in map.iter().enumerate() {
            if let Some(j) = opt
                && (j >= dst.len() || src[i] != dst[j])
            {
                return None;
            }
        }
        Some(Self { src, dst, map })
    }

    /// Identity morphism `id : S -> S`.
    pub fn id(shape: Vec<usize>) -> Option<Self> {
        let map = (0..shape.len()).map(Some).collect();
        Self::new(shape.clone(), shape, map)
    }

    /// Compose `self ∘ other : other.src -> self.dst` (`[CSV26]`, Main Theorem
    /// 2).
    pub fn comp(&self, other: &Self) -> Option<Self> {
        if other.dst != self.src {
            return None;
        }
        let map = other
            .map
            .iter()
            .map(|opt| opt.and_then(|j| self.map[j]))
            .collect();
        Self::new(other.src.clone(), self.dst.clone(), map)
    }

    /// Complement `f^c` including all target modes not hit by `f` (`[CSV26]`,
    /// Main Theorem 4).
    pub fn complement(&self) -> Self {
        let mut hit = vec![false; self.dst.len()];
        for j in self.map.iter().flatten() {
            hit[*j] = true;
        }
        let mut src = Vec::new();
        let mut map = Vec::new();
        for (j, &t) in self.dst.iter().enumerate() {
            if !hit[j] {
                src.push(t);
                map.push(Some(j));
            }
        }
        Self {
            src,
            dst: self.dst.clone(),
            map,
        }
    }

    /// Encoded flat layout `L_f` (`[CSV26]`).
    pub fn to_layout(&self) -> FlatLayout {
        let stride = self
            .map
            .iter()
            .map(|opt| match opt {
                None => 0,
                Some(j) => prefix_prod(&self.dst, *j),
            })
            .collect();
        FlatLayout {
            shape: self.src.clone(),
            stride,
        }
    }
}

/// FlexAttention block-mask tile classification shared across CPU, Metal, and
/// CUDA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileKind {
    Empty,
    Partial,
    Full,
}

/// Classify a `(q_lo..q_hi, k_lo..k_hi)` attention tile under `mask` so all
/// backends skip `Empty` tiles and omit per-element masking on `Full` tiles.
pub const fn classify_tile(
    mask: AttnMask,
    q_lo: usize,
    q_hi: usize,
    k_lo: usize,
    k_hi: usize,
    shift: isize,
    canvas0: usize,
) -> TileKind {
    if q_lo >= q_hi || k_lo >= k_hi {
        return TileKind::Empty;
    }
    match mask {
        AttnMask::None => TileKind::Full,
        AttnMask::Causal => {
            let max_lim = (q_hi - 1) as isize + shift;
            let min_lim = q_lo as isize + shift;
            if (k_lo as isize) > max_lim {
                TileKind::Empty
            } else if ((k_hi - 1) as isize) <= min_lim {
                TileKind::Full
            } else {
                TileKind::Partial
            }
        }
        AttnMask::Canvas => {
            let max_lim = (q_hi - 1) as isize + shift;
            let min_lim = q_lo as isize + shift;
            if (k_lo as isize) > max_lim {
                TileKind::Empty
            } else if k_hi <= canvas0 && ((k_hi - 1) as isize) <= min_lim {
                TileKind::Full
            } else {
                TileKind::Partial
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_colmajor() {
        let l = FlatLayout::col_major(vec![4, 8, 2]).unwrap();
        for idx in 0..l.size() {
            assert_eq!(l.eval(idx), idx);
        }
    }

    #[test]
    fn test_coalesce() {
        let l = FlatLayout::new(vec![2, 4, 3], vec![1, 2, 16]).unwrap();
        let c = l.coalesce();
        assert_eq!(c.shape, vec![8, 3]);
        assert_eq!(c.stride, vec![1, 16]);
        for idx in 0..l.size() {
            assert_eq!(c.eval(idx), l.eval(idx));
        }
    }

    #[test]
    fn test_morphcomp() {
        let f = TupleMorph::new(vec![2, 2], vec![2, 2], vec![Some(1), Some(0)]).unwrap();
        let g = TupleMorph::new(vec![2, 2], vec![5, 2, 2], vec![Some(1), Some(2)]).unwrap();
        let gf = g.comp(&f).unwrap();
        let lf = f.to_layout();
        let lg = g.to_layout();
        let lgf = gf.to_layout();
        for idx in 0..lf.size() {
            assert_eq!(lgf.eval(idx), lg.eval(lf.eval(idx)));
        }
    }

    #[test]
    fn test_complement() {
        let f = TupleMorph::new(vec![2, 2], vec![2, 5, 2, 5], vec![Some(0), Some(2)]).unwrap();
        let fc = f.complement();
        assert_eq!(fc.to_layout().shape, vec![5, 5]);
        assert_eq!(fc.to_layout().stride, vec![2, 20]);
        assert_eq!(f.to_layout().size() * fc.to_layout().size(), 100);
    }

    #[test]
    fn test_blockmask() {
        assert_eq!(
            classify_tile(AttnMask::None, 0, 32, 32, 64, 0, 0),
            TileKind::Full
        );
        assert_eq!(
            classify_tile(AttnMask::Causal, 0, 32, 32, 64, 0, 0),
            TileKind::Empty
        );
        assert_eq!(
            classify_tile(AttnMask::Causal, 32, 64, 0, 32, 0, 0),
            TileKind::Full
        );
        assert_eq!(
            classify_tile(AttnMask::Causal, 32, 64, 32, 64, 0, 0),
            TileKind::Partial
        );
        assert_eq!(
            classify_tile(AttnMask::Canvas, 32, 64, 0, 32, 0, 32),
            TileKind::Full
        );
        assert_eq!(
            classify_tile(AttnMask::Canvas, 0, 32, 32, 64, 0, 32),
            TileKind::Empty
        );
    }
}
