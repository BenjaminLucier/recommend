use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::hash::Hash;
use std::iter;

use crate::ids::Ids;
use crate::{Ranking, Recommendation};

/// An item, by number, and its score. The greater one is better: the higher score, and in a tie,
/// the lower item number.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Scored {
    pub(crate) item: usize,
    pub(crate) score: f64,
}

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> Ordering {
        let by_score = self.score.total_cmp(&other.score);
        by_score.then(other.item.cmp(&self.item))
    }
}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Scored {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Scored {}

/// Cuts `scored` down to the `k` best, best first.
pub(crate) fn keep_best(scored: &mut Vec<Scored>, k: usize) {
    // Set the best k apart first, so only those are sorted.
    if k < scored.len() {
        scored.select_nth_unstable_by(k, |a, b| b.cmp(a));
        scored.truncate(k);
    }
    scored.sort_unstable_by(|a, b| b.cmp(a));
}

/// `scored`, best first. A heap finds each one when it is asked for, so the rest are never sorted.
/// `items` holds the caller's ids in number order.
pub(crate) fn ranking<I>(scored: Vec<Scored>, items: &[I]) -> Ranking<'_, I> {
    let mut heap = BinaryHeap::from(scored);
    Box::new(iter::from_fn(move || Some(named(heap.pop()?, items))))
}

/// Every item with a score above 0, best first. `scores` has one for each of `items`.
pub(crate) fn positive_ranking<I>(scores: Vec<impl Into<f64>>, items: &[I]) -> Ranking<'_, I> {
    let numbered = scores.into_iter().map(Into::into).enumerate();
    let positive = numbered.filter(|&(_, score)| score > 0.0);
    let positive = positive.map(|(item, score)| Scored { item, score });
    ranking(positive.collect(), items)
}

/// The score of each of `items`, as [`positive_ranking`] would give it: `None` for an item the
/// model doesn't know or whose score isn't above 0. `scores` has one for each of `ids`.
pub(crate) fn positive_scores<I: Clone + Eq + Hash>(
    scores: &[impl Into<f64> + Copy],
    ids: &Ids<I>,
    items: &[I],
) -> Vec<Option<f64>> {
    let score = |item| {
        let score = scores[ids.find(item)?].into();
        (score > 0.0).then_some(score)
    };
    items.iter().map(score).collect()
}

/// The item's number back to the caller's id.
pub(crate) fn named<I>(Scored { item, score }: Scored, items: &[I]) -> Recommendation<'_, I> {
    Recommendation {
        item: &items[item],
        score,
    }
}
