use crate::format::Format;
use std::hash::Hash;

use crate::check::{at_least_one, not_empty};
use crate::maths::cast::as_f64;
use crate::models::item_neighbors::ItemNeighbors;
use crate::{Fit, Interactions, Ranking, Recommend, Result};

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
/// history that have it as a neighbour. So a history of one item gives its neighbours, most similar
/// first.
///
/// Ties go to the item that appeared first in the data.
///
/// Fitting compares every pair of items within each user's history, so time grows with the square
/// of the longest histories. Consider dropping bots and other extreme users first.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default, deny_unknown_fields)
)]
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
            format: Format,
            neighbors: ItemNeighbors::learn(data, self.n_neighbors, |_| 1.0, cosine),
        })
    }
}

/// A fitted [`ItemKNN`].
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash"))
)]
pub struct FittedItemKNN<I> {
    /// The version of the saved format.
    #[cfg_attr(
        not(feature = "serde"),
        expect(dead_code, reason = "only saving and loading read it")
    )]
    format: Format,
    neighbors: ItemNeighbors<I>,
}

impl<I: Clone + Eq + Hash> Recommend<I> for FittedItemKNN<I> {
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
        self.neighbors.rank(history)
    }

    fn score(&self, history: &[I], items: &[I]) -> Vec<Option<f64>> {
        self.neighbors.score(history, items)
    }
}
