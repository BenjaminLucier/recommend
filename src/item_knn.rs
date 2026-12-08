use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use crate::ids::Ids;
use crate::{Fit, Interactions, Recommend, RecommendError, Recommendation, Result};

/// Recommends items that share users with the ones in the history: people who chose this also
/// chose that.
///
/// The similarity of two items is the cosine of their sets of users,
///
/// ```text
/// similarity(a, b) = users of both / sqrt(users of a * users of b)
/// ```
///
/// which is 1 when the same people chose both and 0 when nobody did. Dividing by the items' own
/// popularity stops a hit from being similar to everything. Each item keeps its nearest
/// neighbours, and a recommendation's score is the sum of its similarities to the items in the
/// history that have it as a neighbour.
///
/// Ties go to the item that appeared first in the data.
///
/// Fitting compares every pair of items within each user's history, so time grows with the square
/// of the longest histories. Consider dropping bots and other extreme users first.
#[derive(Debug, Clone)]
pub struct ItemKNN {
    n_neighbors: usize,
}

impl ItemKNN {
    /// 20 neighbours per item.
    pub fn new() -> Self {
        Self { n_neighbors: 20 }
    }

    /// How many neighbours each item keeps, at least 1. More neighbours reach more items, but
    /// weaker links.
    #[must_use]
    pub fn with_n_neighbors(mut self, n_neighbors: usize) -> Self {
        self.n_neighbors = n_neighbors;
        self
    }
}

impl Default for ItemKNN {
    fn default() -> Self {
        Self::new()
    }
}

impl<U, I: Clone> Fit<Interactions<U, I>> for ItemKNN {
    type Fitted = FittedItemKNN<I>;

    fn fit(&self, data: &Interactions<U, I>) -> Result<FittedItemKNN<I>> {
        if self.n_neighbors == 0 {
            return Err(RecommendError::InvalidParameter {
                name: "n_neighbors",
                reason: "must be at least 1",
            });
        }
        if data.n_interactions() == 0 {
            return Err(RecommendError::EmptyInput);
        }

        let histories: Vec<&[usize]> = data.item_numbers_by_user().collect();
        let mut users_of = vec![Vec::new(); data.n_items()];
        for (user, history) in histories.iter().enumerate() {
            for &item in *history {
                users_of[item].push(user);
            }
        }
        let n_users: Vec<f64> = users_of.iter().map(|users| as_f64(users.len())).collect();

        // How many users each item shares with the current one. Reset after each item by
        // visiting only the items that were counted.
        let mut n_shared = vec![0_u32; data.n_items()];
        let mut neighbors = Vec::with_capacity(data.n_items());
        for (item, users) in users_of.iter().enumerate() {
            let mut sharing = Vec::new();
            for &user in users {
                for &other in histories[user] {
                    if other != item {
                        if n_shared[other] == 0 {
                            sharing.push(other);
                        }
                        n_shared[other] += 1;
                    }
                }
            }
            let mut similar: Vec<Scored> = sharing
                .into_iter()
                .map(|other| Scored {
                    item: other,
                    score: f64::from(std::mem::take(&mut n_shared[other]))
                        / (n_users[item] * n_users[other]).sqrt(),
                })
                .collect();
            keep_best(&mut similar, self.n_neighbors);
            similar.shrink_to_fit();
            neighbors.push(similar);
        }
        Ok(FittedItemKNN {
            items: data.item_ids().clone(),
            neighbors,
        })
    }
}

/// A fitted [`ItemKNN`].
#[derive(Debug, Clone)]
pub struct FittedItemKNN<I> {
    items: Ids<I>,
    /// Each item's nearest neighbours and their similarities, most similar first.
    neighbors: Vec<Vec<Scored>>,
}

impl<I: Clone + Eq + Hash> FittedItemKNN<I> {
    /// The `k` items most similar to this one, best first, or `None` if the model doesn't know it.
    ///
    /// There are at most as many as the model keeps neighbours.
    ///
    /// ```
    /// use recommend::{Fit, Interactions, ItemKNN};
    ///
    /// let plays = Interactions::implicit([("ana", "dune"), ("ana", "alien"), ("ben", "dune")]);
    /// let model = ItemKNN::new().fit(&plays)?;
    ///
    /// assert_eq!(model.similar_items("dune", 5).unwrap()[0].item, &"alien");
    /// assert!(model.similar_items("heat", 5).is_none());
    /// # Ok::<(), recommend::RecommendError>(())
    /// ```
    pub fn similar_items<Q>(&self, item: &Q, k: usize) -> Option<Vec<Recommendation<'_, I>>>
    where
        I: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let neighbors = &self.neighbors[self.items.find(item)?];
        Some(self.named(&neighbors[..k.min(neighbors.len())]))
    }
}

impl<I> FittedItemKNN<I> {
    /// Numbers back to the caller's ids.
    fn named(&self, scored: &[Scored]) -> Vec<Recommendation<'_, I>> {
        let items = self.items.as_slice();
        scored
            .iter()
            .map(|&Scored { item, score }| Recommendation {
                item: &items[item],
                score,
            })
            .collect()
    }
}

impl<I: Clone + Eq + Hash> Recommend<I> for FittedItemKNN<I> {
    fn recommend(&self, history: &[I], k: usize) -> Vec<Recommendation<'_, I>> {
        let mut seen = HashSet::new();
        let mut scores: HashMap<usize, f64> = HashMap::new();
        for item in history.iter().filter_map(|item| self.items.find(item)) {
            if seen.insert(item) {
                for neighbor in &self.neighbors[item] {
                    *scores.entry(neighbor.item).or_default() += neighbor.score;
                }
            }
        }
        let mut best: Vec<Scored> = scores
            .into_iter()
            .filter(|(item, _)| !seen.contains(item))
            .map(|(item, score)| Scored { item, score })
            .collect();
        keep_best(&mut best, k);
        self.named(&best)
    }
}

/// An item, by number, and its score.
#[derive(Debug, Clone, Copy)]
struct Scored {
    item: usize,
    score: f64,
}

/// Cuts `scored` down to the `k` best, best first. Ties go to the lower item number.
fn keep_best(scored: &mut Vec<Scored>, k: usize) {
    let best_first = |a: &Scored, b: &Scored| b.score.total_cmp(&a.score).then(a.item.cmp(&b.item));
    // Set the best k apart first, so only those are sorted.
    if k < scored.len() {
        scored.select_nth_unstable_by(k, best_first);
        scored.truncate(k);
    }
    scored.sort_unstable_by(best_first);
}

#[expect(
    clippy::cast_precision_loss,
    reason = "a count of users is far below 2^52, where f64 stops being exact"
)]
fn as_f64(count: usize) -> f64 {
    count as f64
}
