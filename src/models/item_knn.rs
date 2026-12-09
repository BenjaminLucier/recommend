use std::borrow::Borrow;
use std::hash::Hash;

use crate::check::{at_least_one, not_empty};
use crate::maths::cast::as_f64;
use crate::models::item_neighbors::ItemNeighbors;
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
        let n_users: Vec<f64> = data
            .users_by_item()
            .iter()
            .map(|u| as_f64(u.len()))
            .collect();
        let cosine = |item: usize, other: usize, n_shared: f64| {
            n_shared / (n_users[item] * n_users[other]).sqrt()
        };
        Ok(FittedItemKNN {
            neighbors: ItemNeighbors::learn(data, self.n_neighbors, |_| 1.0, cosine),
        })
    }
}

/// A fitted [`ItemKNN`].
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        transparent,
        bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash")
    )
)]
pub struct FittedItemKNN<I> {
    neighbors: ItemNeighbors<I>,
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
        self.neighbors.similar(item, k)
    }
}

impl<I: Clone + Eq + Hash> Recommend<I> for FittedItemKNN<I> {
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
        self.neighbors.rank(history)
    }

    fn score(&self, history: &[I], items: &[I]) -> Vec<Option<f64>> {
        self.neighbors.score(history, items)
    }
}
