use crate::format::Format;
use std::cmp::Reverse;
use std::collections::HashSet;
use std::hash::Hash;

use crate::check::not_empty;
use crate::{Fit, Interactions, Ranking, Recommend, Recommendation, Result};

/// Recommends what most people interacted with, the same for everyone.
///
/// It is the baseline: a model that can't beat it has learned nothing about taste. It is also a
/// fallback for people with no history.
///
/// An item's score is how many users interacted with it. Ties go to the item that appeared first.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Popularity;

impl Popularity {
    /// There is nothing to set.
    pub fn new() -> Self {
        Self
    }
}

impl<U, I: Clone> Fit<Interactions<U, I>> for Popularity {
    type Fitted = FittedPopularity<I>;

    fn fit(&self, data: &Interactions<U, I>) -> Result<FittedPopularity<I>> {
        not_empty(data)?;
        let mut n_users = vec![0_u32; data.n_items()];
        for &item in data.item_numbers() {
            n_users[item] += 1;
        }
        let mut ranking: Vec<(I, u32)> = data.items().iter().cloned().zip(n_users).collect();
        // Stable, so ties keep the order the items appeared in.
        ranking.sort_by_key(|&(_, n_users)| Reverse(n_users));
        Ok(FittedPopularity {
            format: Format,
            ranking,
        })
    }
}

/// A fitted [`Popularity`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FittedPopularity<I> {
    /// The version of the saved format.
    #[cfg_attr(
        not(feature = "serde"),
        expect(dead_code, reason = "only saving and loading read it")
    )]
    format: Format,
    /// Every item and how many users interacted with it, most popular first.
    ranking: Vec<(I, u32)>,
}

impl<I: Clone + Eq + Hash> Recommend<I> for FittedPopularity<I> {
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
        let seen: HashSet<I> = history.iter().cloned().collect();
        let unseen = self
            .ranking
            .iter()
            .filter(move |(item, _)| !seen.contains(item));
        Box::new(unseen.map(|(item, n_users)| Recommendation {
            item,
            score: f64::from(*n_users),
        }))
    }
}
