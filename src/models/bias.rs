use crate::format::Format;
use std::hash::Hash;

use crate::check::{not_empty, positive};
use crate::ids::Ids;
use crate::maths::cast::as_f64;
use crate::models::ratings::{Scale, usable};
use crate::{Explicit, Fit, Interactions, Predict, Result};

/// Predicts ratings from how good an item is and how generous a person is, and nothing about taste.
///
/// ```text
/// rating = mean of all ratings + the person's bias + the item's bias
/// ```
///
/// It is the baseline for ratings: a model that can't beat it has learned nothing about taste.
///
/// Biases are the ones that minimise the squared error plus `l2` times their squares, which pulls
/// the bias of anyone or anything with few ratings towards 0.
///
/// ```
/// use recommend::{Bias, Fit, Interactions, Predict};
///
/// let ratings = Interactions::explicit([
///     ("ana", "dune", 5.0),
///     ("ana", "heat", 3.0),
///     ("ben", "dune", 4.0),
///     ("ben", "heat", 2.0),
/// ])?;
/// let model = Bias::new().with_l2(0.1).fit(&ratings)?;
///
/// // Someone new who liked Heat more than most will like Dune even more.
/// let predicted = model.predict(&[("heat", 3.0)], &["dune"]);
/// assert!(predicted[0] > 4.5);
/// # Ok::<(), recommend::RecommendError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default, deny_unknown_fields)
)]
pub struct Bias {
    l2: f64,
}

impl Bias {
    /// An `l2` of 5.
    pub fn new() -> Self {
        Self { l2: 5.0 }
    }

    /// How strongly biases are pulled towards 0, above 0. It works like this many extra ratings
    /// with no bias, for every person and item.
    #[must_use]
    pub fn with_l2(mut self, l2: f64) -> Self {
        self.l2 = l2;
        self
    }
}

impl Default for Bias {
    fn default() -> Self {
        Self::new()
    }
}

/// People and items take turns this many times. The biases settle well before that.
const N_ITERATIONS: usize = 20;

impl<U, I: Clone> Fit<Interactions<U, I, Explicit>> for Bias {
    type Fitted = FittedBias<I>;

    fn fit(&self, data: &Interactions<U, I, Explicit>) -> Result<FittedBias<I>> {
        positive("l2", self.l2)?;
        not_empty(data)?;
        let scale = Scale::new(data.values());
        let by_user = data.ratings_by_user();
        let by_item = data.ratings_by_item();
        let mut items = vec![0.0; data.n_items()];
        for _ in 0..N_ITERATIONS {
            let users: Vec<f64> = by_user
                .iter()
                .map(|ratings| bias(ratings, &items, scale.mean, self.l2))
                .collect();
            for (item, ratings) in items.iter_mut().zip(&by_item) {
                *item = bias(ratings, &users, scale.mean, self.l2);
            }
        }
        Ok(FittedBias {
            format: Format,
            items: data.item_ids().clone(),
            biases: items,
            scale,
            l2: self.l2,
        })
    }
}

/// How far these ratings are above what `others`, the biases on the other side, explain.
fn bias(ratings: &[(usize, f64)], others: &[f64], mean: f64, l2: f64) -> f64 {
    let left = ratings.iter().map(|&(n, rating)| rating - mean - others[n]);
    left.sum::<f64>() / (as_f64(ratings.len()) + l2)
}

/// A fitted [`Bias`].
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "SavedBias<I>",
        bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash")
    )
)]
pub struct FittedBias<I> {
    /// The version of the saved format.
    #[cfg_attr(
        not(feature = "serde"),
        expect(dead_code, reason = "only saving and loading read it")
    )]
    format: Format,
    items: Ids<I>,
    biases: Vec<f64>,
    scale: Scale,
    l2: f64,
}

/// A saved [`FittedBias`], before it is checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(bound = "I: serde::Deserialize<'de> + Clone + Eq + Hash")]
struct SavedBias<I> {
    format: Format,
    items: Ids<I>,
    biases: Vec<f64>,
    scale: Scale,
    l2: f64,
}

#[cfg(feature = "serde")]
impl<I> TryFrom<SavedBias<I>> for FittedBias<I> {
    type Error = &'static str;

    fn try_from(saved: SavedBias<I>) -> Result<Self, &'static str> {
        if saved.biases.len() != saved.items.as_slice().len() {
            return Err("the biases don't match the items");
        }
        Ok(Self {
            format: saved.format,
            items: saved.items,
            biases: saved.biases,
            scale: saved.scale,
            l2: saved.l2,
        })
    }
}

impl<I: Clone + Eq + Hash> Predict<I> for FittedBias<I> {
    fn predict(&self, ratings: &[(I, f64)], items: &[I]) -> Vec<f64> {
        let ratings = usable(&self.items, ratings);
        let person = self.scale.mean + bias(&ratings, &self.biases, self.scale.mean, self.l2);
        let item_bias = |item| self.items.find(item).map_or(0.0, |item| self.biases[item]);
        items
            .iter()
            .map(|item| self.scale.clip(person + item_bias(item)))
            .collect()
    }
}
