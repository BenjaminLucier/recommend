use crate::format::Format;
use std::hash::Hash;

use crate::check::{at_least_one, not_empty};
use crate::maths::cast::as_f64;
use crate::models::item_neighbors::ItemNeighbors;
use crate::{Fit, Interactions, Ranking, Recommend, RecommendError, Result};

/// Recommends items a short random walk reaches from the history, made fairer to less popular
/// items.
///
/// The walk goes from an item to someone who chose it, then to another item they chose, each step
/// picked at random. How likely it is to go from `a` to `b`, with each step's chance raised to the
/// power `alpha`, divided by `b`'s popularity to the power `beta`, is how similar `b` is to `a`:
///
/// ```text
/// similarity(a, b) = sum over users of both (1 / users of a × 1 / items of the user)^alpha
///                    / (users of b)^beta
/// ```
///
/// This is `RP3beta`, from Paudel et al., "Updatable, Accurate, Diverse, and Scalable Recommendations
/// for Interactive Applications" (2017). Like [`ItemKNN`](crate::ItemKNN), each item keeps its
/// nearest neighbours, and a recommendation's score is the sum of its similarities to the items in
/// the history that have it as a neighbour. Unlike it, a user who chose many items links them less,
/// and a hit is held back by `beta`.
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
pub struct RP3beta {
    n_neighbors: usize,
    alpha: f64,
    beta: f64,
}

impl RP3beta {
    /// 100 neighbours per item, an `alpha` of 0.5 and a `beta` of 0.5.
    pub fn new() -> Self {
        Self {
            n_neighbors: 100,
            alpha: 0.5,
            beta: 0.5,
        }
    }

    /// How many neighbours each item keeps, at least 1. More neighbours reach more items, but
    /// weaker links.
    #[must_use]
    pub fn with_n_neighbors(mut self, n_neighbors: usize) -> Self {
        self.n_neighbors = n_neighbors;
        self
    }

    /// The power each step's chance is raised to, at least 0. Above 1, the walk's likely steps
    /// count for more than its unlikely ones.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// How much popular items are held back, at least 0. At 0, not at all.
    ///
    /// It is the setting to tune. On `MovieLens`, 0.5 did best. On check-ins from Gowalla, split by
    /// time, popular places are where people go next, and 0 found three times as much.
    #[must_use]
    pub fn with_beta(mut self, beta: f64) -> Self {
        self.beta = beta;
        self
    }
}

impl Default for RP3beta {
    fn default() -> Self {
        Self::new()
    }
}

/// Refuses a power that is NaN, infinite or below 0.
fn power(name: &'static str, value: f64) -> Result<()> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(RecommendError::InvalidParameter {
            name,
            reason: "must be finite and at least 0",
        })
    }
}

impl<U, I: Clone> Fit<Interactions<U, I>> for RP3beta {
    type Fitted = FittedRP3beta<I>;

    fn fit(&self, data: &Interactions<U, I>) -> Result<FittedRP3beta<I>> {
        at_least_one("n_neighbors", self.n_neighbors)?;
        power("alpha", self.alpha)?;
        power("beta", self.beta)?;
        not_empty(data)?;
        let n_users: Vec<f64> = data
            .users_by_item()
            .iter()
            .map(|u| as_f64(u.len()))
            .collect();
        let n_items: Vec<f64> = data
            .item_numbers_by_user()
            .map(|i| as_f64(i.len()))
            .collect();
        let (alpha, beta) = (self.alpha, self.beta);
        let from_user = |user: usize| n_items[user].powf(-alpha);
        let similarity = |item: usize, other: usize, total: f64| {
            total * n_users[item].powf(-alpha) / n_users[other].powf(beta)
        };
        Ok(FittedRP3beta {
            format: Format,
            neighbors: ItemNeighbors::learn(data, self.n_neighbors, from_user, similarity),
        })
    }
}

/// A fitted [`RP3beta`].
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash"))
)]
pub struct FittedRP3beta<I> {
    /// The version of the saved format.
    #[cfg_attr(
        not(feature = "serde"),
        expect(dead_code, reason = "only saving and loading read it")
    )]
    format: Format,
    neighbors: ItemNeighbors<I>,
}

impl<I: Clone + Eq + Hash> Recommend<I> for FittedRP3beta<I> {
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
        self.neighbors.rank(history)
    }

    fn score(&self, history: &[I], items: &[I]) -> Vec<Option<f64>> {
        self.neighbors.score(history, items)
    }
}
