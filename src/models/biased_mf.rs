use crate::format::Format;
use std::hash::Hash;

use faer::Mat;
use rayon::prelude::*;

use crate::check::{at_least_one, not_empty, positive};
use crate::ids::Ids;
use crate::maths::cast::as_f64;
use crate::maths::linear::{add_gram, solve};
use crate::maths::random::starting_factors;
use crate::models::ratings::{Scale, usable};
use crate::{Explicit, Fit, Interactions, Predict, RecommendError, Result};

/// Predicts ratings from biases, like [`Bias`](crate::Bias), plus taste: a short list of numbers,
/// called factors, for every person and item.
///
/// ```text
/// rating = mean of all ratings + the person's bias + the item's bias + x·y
/// ```
///
/// where `x` are the person's factors and `y` the item's. This is biased matrix factorisation, the
/// model known from the Netflix Prize, fitted by alternating least squares. It minimises
///
/// ```text
///   sum over ratings    (rating - predicted)²
/// + l2 * sum over people and items    (number of ratings + 50) * |factors|²
/// + 5 * sum over people and items    bias²
/// ```
///
/// so anyone or anything with few ratings is predicted from biases more than from taste.
///
/// The fitted model keeps only the items' side. To predict, it works out the best bias and factors
/// for the ratings it is given.
///
/// Fitting uses every core, through rayon's global thread pool. The same data, settings and
/// machine give the same model, however many cores there are.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default, deny_unknown_fields)
)]
pub struct BiasedMF {
    n_factors: usize,
    n_iterations: usize,
    l2: f64,
    seed: u64,
}

/// How strongly biases are pulled towards 0. The same as [`Bias`](crate::Bias)'s default.
const BIAS_L2: f64 = 5.0;

/// Everyone's and everything's factors are pulled towards 0 as if they had this many more ratings.
/// Found on `MovieLens` 1M and 20M, with the default `l2`.
const EXTRA_RATINGS: f64 = 50.0;

impl BiasedMF {
    /// 32 factors, 10 iterations, an `l2` of 0.05 and a seed of 0.
    pub fn new() -> Self {
        Self {
            n_factors: 32,
            n_iterations: 10,
            l2: 0.05,
            seed: 0,
        }
    }

    /// How many factors each person and item has, at least 1.
    #[must_use]
    pub fn with_n_factors(mut self, n_factors: usize) -> Self {
        self.n_factors = n_factors;
        self
    }

    /// How many times to update every person and then every item, at least 1.
    #[must_use]
    pub fn with_n_iterations(mut self, n_iterations: usize) -> Self {
        self.n_iterations = n_iterations;
        self
    }

    /// How strongly factors are pulled towards 0, above 0. It is the main setting to tune.
    ///
    /// The default suits ratings from 1 to 5. It grows with the scale, so for 0 to 100, start from
    /// about 1.
    #[must_use]
    pub fn with_l2(mut self, l2: f64) -> Self {
        self.l2 = l2;
        self
    }

    /// Where the random starting factors come from.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn check(&self) -> Result<()> {
        at_least_one("n_factors", self.n_factors)?;
        at_least_one("n_iterations", self.n_iterations)?;
        positive("l2", self.l2)
    }
}

impl Default for BiasedMF {
    fn default() -> Self {
        Self::new()
    }
}

impl<U, I: Clone> Fit<Interactions<U, I, Explicit>> for BiasedMF {
    type Fitted = FittedBiasedMF<I>;

    /// # Errors
    ///
    /// Besides the usual ones, `InvalidParameter` if `l2` is so small or large that the numbers
    /// break down.
    fn fit(&self, data: &Interactions<U, I, Explicit>) -> Result<FittedBiasedMF<I>> {
        self.check()?;
        not_empty(data)?;
        let scale = Scale::new(data.values());
        let by_user = data.ratings_by_user();
        let by_item = data.ratings_by_item();

        let mut random = starting_factors(self.n_factors, self.seed);
        let mut items = Side::new(data.n_items(), self.n_factors);
        for row in items.rows.chunks_mut(items.width) {
            row[1..].fill_with(|| random.next().unwrap_or_default());
        }
        for _ in 0..self.n_iterations {
            let updated = items
                .solve_all(&by_user, scale.mean, self.l2)
                .and_then(|users| users.solve_all(&by_item, scale.mean, self.l2));
            items = updated.ok_or(RecommendError::InvalidParameter {
                name: "l2",
                reason: "is too small or too large for this data",
            })?;
        }
        Ok(FittedBiasedMF {
            format: Format,
            items: data.item_ids().clone(),
            side: items,
            scale,
            l2: self.l2,
        })
    }
}

/// The biases and factors of every item, or of every person.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Side {
    /// How many numbers are in a row: the bias, then the factors.
    width: usize,
    /// One row after another.
    rows: Vec<f64>,
}

impl Side {
    fn new(n_rows: usize, n_factors: usize) -> Self {
        let width = n_factors + 1;
        Self {
            width,
            rows: vec![0.0; n_rows * width],
        }
    }

    fn row(&self, row: usize) -> &[f64] {
        &self.rows[row * self.width..][..self.width]
    }

    /// The other side. `ratings` has, for each of them, the rows they go with and the rating.
    fn solve_all(&self, ratings: &[Vec<(usize, f64)>], mean: f64, l2: f64) -> Option<Self> {
        let mut other = Self::new(ratings.len(), self.width - 1);
        other
            .rows
            .par_chunks_mut(self.width)
            .zip(ratings)
            .try_for_each(|(row, ratings)| {
                row.copy_from_slice(&self.solve(ratings, mean, l2)?);
                Some(())
            })?;
        Some(other)
    }

    /// The best bias and factors for these ratings, or `None` if rounding errors or overflow get in
    /// the way.
    ///
    /// The bias is one more factor, which is 1 for everything on this side. What they have to
    /// explain is the rating without the mean and this side's bias.
    fn solve(&self, ratings: &[(usize, f64)], mean: f64, l2: f64) -> Option<Vec<f64>> {
        let mut known = Vec::with_capacity(ratings.len() * self.width);
        let mut right = vec![0.0; self.width];
        for &(row, rating) in ratings {
            let row = self.row(row);
            let left = rating - mean - row[0];
            let start = known.len();
            known.push(1.0);
            known.extend_from_slice(&row[1..]);
            for (sum, value) in right.iter_mut().zip(&known[start..]) {
                *sum += left * value;
            }
        }
        let mut matrix = Mat::zeros(self.width, self.width);
        add_gram(&mut matrix, &known, 1.0);
        matrix[(0, 0)] += BIAS_L2;
        for factor in 1..self.width {
            matrix[(factor, factor)] += l2 * (as_f64(ratings.len()) + EXTRA_RATINGS);
        }
        solve(matrix, right)
    }
}

/// A fitted [`BiasedMF`].
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "SavedBiasedMF<I>",
        bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash")
    )
)]
pub struct FittedBiasedMF<I> {
    /// The version of the saved format.
    #[cfg_attr(
        not(feature = "serde"),
        expect(dead_code, reason = "only saving and loading read it")
    )]
    format: Format,
    items: Ids<I>,
    side: Side,
    scale: Scale,
    l2: f64,
}

/// A saved [`FittedBiasedMF`], before it is checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(bound = "I: serde::Deserialize<'de> + Clone + Eq + Hash")]
struct SavedBiasedMF<I> {
    format: Format,
    items: Ids<I>,
    side: Side,
    scale: Scale,
    l2: f64,
}

#[cfg(feature = "serde")]
impl<I> TryFrom<SavedBiasedMF<I>> for FittedBiasedMF<I> {
    type Error = &'static str;

    fn try_from(saved: SavedBiasedMF<I>) -> Result<Self, &'static str> {
        let Side { width, rows } = &saved.side;
        if *width == 0 || saved.items.as_slice().len().checked_mul(*width) != Some(rows.len()) {
            return Err("the factors don't match the items");
        }
        Ok(Self {
            format: saved.format,
            items: saved.items,
            side: saved.side,
            scale: saved.scale,
            l2: saved.l2,
        })
    }
}

impl<I: Clone + Eq + Hash> Predict<I> for FittedBiasedMF<I> {
    fn predict(&self, ratings: &[(I, f64)], items: &[I]) -> Vec<f64> {
        let ratings = usable(&self.items, ratings);
        let person = if ratings.is_empty() {
            None
        } else {
            // Fitting solved the same equations for everyone in the data, so this failing is next
            // to impossible. If it does, predict as for someone with no ratings.
            self.side.solve(&ratings, self.scale.mean, self.l2)
        };
        let person = person.unwrap_or_else(|| vec![0.0; self.side.width]);
        let predict = |item| {
            let mut rating = self.scale.mean + person[0];
            if let Some(item) = self.items.find(item) {
                let item = self.side.row(item);
                let taste = person[1..].iter().zip(&item[1..]).map(|(x, y)| x * y);
                rating += item[0] + taste.sum::<f64>();
            }
            self.scale.clip(rating)
        };
        items.iter().map(predict).collect()
    }
}
