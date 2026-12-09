use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use crate::check::{at_least_one, not_empty};
use crate::ids::Ids;
use crate::maths::cast::as_f64;
use crate::scored::{Scored, keep_best, named, ranking};
use crate::{Fit, Interactions, Ranking, Recommend, Recommendation, Result};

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
        at_least_one("n_neighbors", self.n_neighbors)?;
        not_empty(data)?;

        let histories: Vec<&[usize]> = data.item_numbers_by_user().collect();
        let users_of = data.users_by_item();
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
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "SavedItemKNN<I>",
        bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash")
    )
)]
pub struct FittedItemKNN<I> {
    items: Ids<I>,
    /// Each item's nearest neighbours and their similarities, most similar first.
    neighbors: Vec<Vec<Scored>>,
}

/// A saved [`FittedItemKNN`], before it is checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(bound = "I: serde::Deserialize<'de> + Clone + Eq + Hash")]
struct SavedItemKNN<I> {
    items: Ids<I>,
    neighbors: Vec<Vec<Scored>>,
}

#[cfg(feature = "serde")]
impl<I> TryFrom<SavedItemKNN<I>> for FittedItemKNN<I> {
    type Error = &'static str;

    fn try_from(saved: SavedItemKNN<I>) -> Result<Self, &'static str> {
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
        let named = |&scored| named(scored, self.items.as_slice());
        Some(neighbors.iter().take(k).map(named).collect())
    }
}

impl<I: Clone + Eq + Hash> Recommend<I> for FittedItemKNN<I> {
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
        let scores = self.scores(history);
        let candidates = scores
            .into_iter()
            .map(|(item, score)| Scored { item, score });
        ranking(candidates.collect(), self.items.as_slice())
    }

    fn score(&self, history: &[I], items: &[I]) -> Vec<Option<f64>> {
        let scores = self.scores(history);
        let score = |item| scores.get(&self.items.find(item)?).copied();
        items.iter().map(score).collect()
    }
}

impl<I: Clone + Eq + Hash> FittedItemKNN<I> {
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
