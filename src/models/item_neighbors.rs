use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use crate::ids::Ids;
use crate::scored::{Scored, keep_best, named, ranking};
use crate::{Interactions, Ranking, Recommendation};

/// Each item's nearest neighbours, as [`ItemKNN`](crate::ItemKNN) and
/// [`RP3beta`](crate::RP3beta) learn them. An item's score is the sum of its similarities to the
/// items in the history that have it as a neighbour.
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "SavedItemNeighbors<I>",
        bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash")
    )
)]
pub(crate) struct ItemNeighbors<I> {
    items: Ids<I>,
    /// Each item's nearest neighbours and their similarities, most similar first.
    neighbors: Vec<Vec<Scored>>,
}

/// Saved [`ItemNeighbors`], before they are checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(bound = "I: serde::Deserialize<'de> + Clone + Eq + Hash")]
struct SavedItemNeighbors<I> {
    items: Ids<I>,
    neighbors: Vec<Vec<Scored>>,
}

#[cfg(feature = "serde")]
impl<I> TryFrom<SavedItemNeighbors<I>> for ItemNeighbors<I> {
    type Error = &'static str;

    fn try_from(saved: SavedItemNeighbors<I>) -> Result<Self, &'static str> {
        let n_items = saved.items.as_slice().len();
        let mut neighbors = saved.neighbors.iter().flatten();
        if saved.neighbors.len() != n_items || neighbors.any(|n| n.item >= n_items) {
            return Err("the neighbours don't match the items");
        }
        Ok(Self {
            items: saved.items,
            neighbors: saved.neighbors,
        })
    }
}

impl<I: Clone> ItemNeighbors<I> {
    /// Keeps each item's `n_neighbors` most similar other items.
    ///
    /// Two items are compared if a user chose both. Each such user adds `shared(user)` to their
    /// total, and `similarity(item, other, total)` is how similar `other` is to `item`.
    pub(crate) fn learn<U>(
        data: &Interactions<U, I>,
        n_neighbors: usize,
        shared: impl Fn(usize) -> f64,
        similarity: impl Fn(usize, usize, f64) -> f64,
    ) -> Self {
        let histories: Vec<&[usize]> = data.item_numbers_by_user().collect();
        let users_of = data.users_by_item();
        let per_user: Vec<f64> = (0..histories.len()).map(shared).collect();

        // What each item shares with the current one. Reset after each item by visiting only the
        // items that were reached.
        let mut totals = vec![0.0; data.n_items()];
        let mut is_reached = vec![false; data.n_items()];
        let mut neighbors = Vec::with_capacity(data.n_items());
        for (item, users) in users_of.iter().enumerate() {
            let mut reached = Vec::new();
            for &user in users {
                for &other in histories[user] {
                    if other != item {
                        if !is_reached[other] {
                            is_reached[other] = true;
                            reached.push(other);
                        }
                        totals[other] += per_user[user];
                    }
                }
            }
            let mut similar: Vec<Scored> = reached
                .into_iter()
                .map(|other| {
                    is_reached[other] = false;
                    let total = std::mem::take(&mut totals[other]);
                    Scored {
                        item: other,
                        score: similarity(item, other, total),
                    }
                })
                .collect();
            keep_best(&mut similar, n_neighbors);
            similar.shrink_to_fit();
            neighbors.push(similar);
        }
        Self {
            items: data.item_ids().clone(),
            neighbors,
        }
    }
}

impl<I: Clone + Eq + Hash> ItemNeighbors<I> {
    /// The `k` items most similar to this one, best first, or `None` if it is unknown.
    pub(crate) fn similar<Q>(&self, item: &Q, k: usize) -> Option<Vec<Recommendation<'_, I>>>
    where
        I: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let neighbors = &self.neighbors[self.items.find(item)?];
        let named = |&scored| named(scored, self.items.as_slice());
        Some(neighbors.iter().take(k).map(named).collect())
    }

    pub(crate) fn rank(&self, history: &[I]) -> Ranking<'_, I> {
        let scores = self.scores(history);
        let candidates = scores
            .into_iter()
            .map(|(item, score)| Scored { item, score });
        ranking(candidates.collect(), self.items.as_slice())
    }

    pub(crate) fn score(&self, history: &[I], items: &[I]) -> Vec<Option<f64>> {
        let scores = self.scores(history);
        let score = |item| scores.get(&self.items.find(item)?).copied();
        items.iter().map(score).collect()
    }

    /// The score of every neighbour of the history's items, by number, without those items.
    fn scores(&self, history: &[I]) -> HashMap<usize, f64> {
        let mut seen = HashSet::new();
        let mut scores: HashMap<usize, f64> = HashMap::new();
        for item in history.iter().filter_map(|item| self.items.find(item)) {
            if seen.insert(item) {
                for neighbor in &self.neighbors[item] {
                    *scores.entry(neighbor.item).or_default() += neighbor.score;
                }
            }
        }
        scores.retain(|item, _| !seen.contains(item));
        scores
    }
}
