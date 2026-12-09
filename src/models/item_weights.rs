use std::hash::Hash;

use crate::Ranking;
use crate::ids::Ids;
use crate::scored::{positive_ranking, positive_scores};

/// A weight from every item to every other, as [`EASE`](crate::EASE) and
/// [`NextItem`](crate::NextItem) learn them.
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "SavedItemWeights<I>",
        bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash")
    )
)]
pub(crate) struct ItemWeights<I> {
    items: Ids<I>,
    /// Row `i` is what item `i` in a history adds to every item's score.
    weights: Vec<f32>,
}

/// Saved [`ItemWeights`], before they are checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(bound = "I: serde::Deserialize<'de> + Clone + Eq + Hash")]
struct SavedItemWeights<I> {
    items: Ids<I>,
    weights: Vec<f32>,
}

#[cfg(feature = "serde")]
impl<I> TryFrom<SavedItemWeights<I>> for ItemWeights<I> {
    type Error = &'static str;

    fn try_from(saved: SavedItemWeights<I>) -> Result<Self, &'static str> {
        let n_items = saved.items.as_slice().len();
        if n_items.checked_mul(n_items) != Some(saved.weights.len()) {
            return Err("the weights don't match the items");
        }
        Ok(Self {
            items: saved.items,
            weights: saved.weights,
        })
    }
}

impl<I> ItemWeights<I> {
    /// `weights` has a row for each of `items`, one after another.
    pub(crate) fn new(items: Ids<I>, weights: Vec<f32>) -> Self {
        let n_items = items.as_slice().len();
        debug_assert_eq!(weights.len(), n_items * n_items);
        Self { items, weights }
    }
}

impl<I: Clone + Eq + Hash> ItemWeights<I> {
    pub(crate) fn items(&self) -> &Ids<I> {
        &self.items
    }

    /// The items with a score above 0, best first, without the `seen` ones. See [`Self::scores`].
    pub(crate) fn rank(
        &self,
        weighted: impl IntoIterator<Item = (usize, f64)>,
        seen: &[usize],
    ) -> Ranking<'_, I> {
        positive_ranking(self.scores(weighted, seen), self.items.as_slice())
    }

    /// The scores [`Self::rank`] would give `items`.
    pub(crate) fn score(
        &self,
        weighted: impl IntoIterator<Item = (usize, f64)>,
        seen: &[usize],
        items: &[I],
    ) -> Vec<Option<f64>> {
        positive_scores(&self.scores(weighted, seen), &self.items, items)
    }

    /// Every item scored by the rows of the `weighted` items, each times how much it counts, and 0
    /// for the `seen` ones.
    fn scores(&self, weighted: impl IntoIterator<Item = (usize, f64)>, seen: &[usize]) -> Vec<f64> {
        let items = self.items.as_slice();
        let mut scores = vec![0.0; items.len()];
        for (item, weight) in weighted {
            let row = &self.weights[item * items.len()..][..items.len()];
            for (score, &value) in scores.iter_mut().zip(row) {
                *score += weight * f64::from(value);
            }
        }
        for &item in seen {
            scores[item] = 0.0;
        }
        scores
    }
}
