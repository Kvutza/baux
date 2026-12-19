use crate::neighbor_index::distance::l2_f32;
use crate::neighbor_index::error::BpannError;
use crate::neighbor_index::index::build::BpannIndex;
use crate::neighbor_index::index::search::{
    MmapSearchStore, refine_store, search_store, search_tree,
};
use crate::neighbor_index::tuning::BpannTuning;

use super::IncrementalIndex;

fn search_budget(fragment_count: usize, indexed_rows: usize, tuning: &BpannTuning) -> usize {
    if fragment_count <= 2 {
        return fragment_count;
    }
    let scaled = (indexed_rows / tuning.search_fragment).max(2);
    scaled.min(fragment_count).min(tuning.search_limit)
}

fn search_width(_indexed_rows: usize, tuning: &BpannTuning) -> usize {
    tuning.search_width
}

impl IncrementalIndex {
    pub fn search_candidates(
        &self,
        query_f32: &[f32],
        k: usize,
        store: Option<&MmapSearchStore<'_>>,
        tuning: &BpannTuning,
    ) -> Result<Vec<(u32, f32)>, BpannError> {
        let budget = search_budget(self.indices.len(), self.indexed_rows, tuning);
        let indices_to_search: Vec<&BpannIndex> = if self.indices.len() <= budget {
            self.indices.iter().collect()
        } else {
            let mut ranked: Vec<(f32, &BpannIndex)> = self
                .indices
                .iter()
                .map(|index| {
                    let centroid = index.root_centroid();
                    let dist = if centroid.is_empty() {
                        f32::INFINITY
                    } else {
                        l2_f32(query_f32, &centroid)
                    };
                    (dist, index)
                })
                .collect();
            ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            ranked
                .into_iter()
                .take(budget)
                .map(|(_, index)| index)
                .collect()
        };
        let per_fragment_k = k
            .saturating_mul(self.indices.len())
            .div_ceil(indices_to_search.len().max(1))
            .max(k);
        let mut merged: Vec<(u32, f32)> = Vec::new();
        for index in indices_to_search {
            merged.extend(search_candidates(
                index,
                query_f32,
                per_fragment_k,
                store,
                tuning,
            )?);
        }
        merged.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        merged.truncate(k);
        Ok(merged)
    }

    pub fn search_default(
        &self,
        query_f32: &[f32],
        k: usize,
        store: Option<&MmapSearchStore<'_>>,
    ) -> Result<Vec<(u32, f32)>, BpannError> {
        self.search_candidates(query_f32, k, store, &self.tuning)
    }

    pub fn index_bytes(&self) -> usize {
        self.indices.iter().map(|i| i.index_bytes()).sum()
    }
}

fn search_candidates(
    index: &BpannIndex,
    query: &[f32],
    k: usize,
    store: Option<&MmapSearchStore<'_>>,
    tuning: &BpannTuning,
) -> Result<Vec<(u32, f32)>, BpannError> {
    let rows = index.header.indexed_rows;
    // Mode cliffs are call-time tuning. On-disk skip edges reflect build-time
    // limits and may be empty if limits changed since the fragment was
    // built.
    if tuning.exhaustive_search(rows) {
        search_store(index, query, k, store)
    } else {
        let beam = search_width(rows, tuning);
        let mut visited = Vec::new();
        if tuning.refine_search(rows) {
            refine_store(index, query, k, beam, &mut visited, store)
        } else {
            search_tree(index, query, k, beam, store)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_max() {
        let tuning = BpannTuning::default();
        // Default search_limit=1: with many fragments, search only one.
        assert_eq!(search_budget(1, 100_000, &tuning), 1);
        assert_eq!(search_budget(2, 100_000, &tuning), 2);
        assert_eq!(search_budget(8, 100_000, &tuning), 1);
        assert_eq!(search_budget(32, 800_000, &tuning), 1);
    }
}
