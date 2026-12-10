use crate::format::Format;
use std::hash::Hash;

use faer::Mat;

use crate::check::{fits, not_empty, positive};
use crate::maths::cast::narrow;
use crate::maths::linear::invert;
use crate::models::item_weights::ItemWeights;
use crate::{Fit, Interactions, Ranking, Recommend, RecommendError, Result};

/// Learns how much each item says about every other, all at once.
///
/// This is EASE, from Steck's "Embarrassingly Shallow Autoencoders for Sparse Data" (2019). It
/// finds the item-by-item weights that best rebuild everyone's history from itself, when no item
/// may be used to predict itself:
///
/// ```text
/// P = inverse(G + l2 * I)         G[i, j] = users of both i and j
/// weight(i, j) = -P[i, j] / P[j, j]
/// ```
///
/// A recommendation's score is the sum of the weights from the items in the history to it. Where
/// [`ItemKNN`](crate::ItemKNN) looks at two items at a time, EASE weighs them all together, so
/// items that say the same thing share the credit. Weights can be negative.
///
/// Only items with a score above 0 are recommended: for the others, the history says nothing or
/// speaks against them. Ties go to the item that appeared first in the data.
///
/// # Size
///
/// EASE is for catalogues of up to tens of thousands of items, with any number of users. For `n`
/// items, fitting takes time that grows with `n³` and up to about `24 n²` bytes of memory, and
/// the fitted model keeps `4 n²`: 9.6 GB and 1.6 GB for 20,000 items. Larger catalogues are refused
/// unless you raise [`with_max_items`](EASE::with_max_items).
///
/// Fitting uses every core, through rayon's global thread pool.
///
/// ```
/// use recommend::{EASE, Fit, Interactions, Recommend};
///
/// let plays = Interactions::implicit([
///     ("ana", "alien"),
///     ("ana", "dune"),
///     ("ben", "alien"),
///     ("ben", "dune"),
///     ("cleo", "heat"),
/// ]);
/// let model = EASE::new().with_l2(1.0).fit(&plays)?;
///
/// let recommended = model.recommend(&["alien"], 10);
/// assert_eq!(recommended.len(), 1);
/// assert_eq!(recommended[0].item, &"dune");
/// # Ok::<(), recommend::RecommendError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default, deny_unknown_fields)
)]
pub struct EASE {
    l2: f64,
    max_items: usize,
}

impl EASE {
    /// An `l2` of 500 and at most 20,000 items.
    pub fn new() -> Self {
        Self {
            l2: 500.0,
            max_items: 20_000,
        }
    }

    /// How strongly weights are pulled towards 0, above 0. It is the one setting to tune.
    ///
    /// It is measured in users: links between items with far fewer users than this count for
    /// little. Try 100 to 1,000, and less for small data.
    #[must_use]
    pub fn with_l2(mut self, l2: f64) -> Self {
        self.l2 = l2;
        self
    }

    /// The largest catalogue to fit. It is there so that a huge one is an error instead of using
    /// up the machine's memory.
    #[must_use]
    pub fn with_max_items(mut self, max_items: usize) -> Self {
        self.max_items = max_items;
        self
    }
}

impl Default for EASE {
    fn default() -> Self {
        Self::new()
    }
}

impl<U, I: Clone> Fit<Interactions<U, I>> for EASE {
    type Fitted = FittedEASE<I>;

    /// # Errors
    ///
    /// Besides the usual ones, `TooManyItems` above `max_items`, and `InvalidParameter` if `l2` is
    /// so small that rounding errors swamp it.
    fn fit(&self, data: &Interactions<U, I>) -> Result<FittedEASE<I>> {
        positive("l2", self.l2)?;
        not_empty(data)?;
        fits(data.n_items(), self.max_items)?;

        let mut gram = shared_users(data);
        for item in 0..data.n_items() {
            gram[(item, item)] += self.l2;
        }
        let inverse = invert(gram).ok_or(RecommendError::InvalidParameter {
            name: "l2",
            reason: "is too small for this data",
        })?;
        Ok(FittedEASE {
            format: Format,
            weights: ItemWeights::new(data.item_ids().clone(), weights(&inverse)),
        })
    }
}

/// How many users each pair of items shares, and on the diagonal, how many each item has. Only the
/// lower triangle is filled in.
fn shared_users<U, I>(data: &Interactions<U, I>) -> Mat<f64> {
    let histories: Vec<&[usize]> = data.item_numbers_by_user().collect();
    let mut shared = Mat::zeros(data.n_items(), data.n_items());
    for (item, users) in data.users_by_item().iter().enumerate() {
        let column = shared.col_as_slice_mut(item);
        for &user in users {
            for &other in histories[user] {
                if other >= item {
                    column[other] += 1.0;
                }
            }
        }
    }
    shared
}

/// `-P[i, j] / P[j, j]` row by row, with a diagonal of 0, from the lower triangle of `P`.
fn weights(inverse: &Mat<f64>) -> Vec<f32> {
    let n = inverse.nrows();
    let mut weights = vec![0.0; n * n];
    for a in 0..n {
        let column = inverse.col_as_slice(a);
        for b in a + 1..n {
            weights[b * n + a] = narrow(-column[b] / column[a]);
            weights[a * n + b] = narrow(-column[b] / inverse[(b, b)]);
        }
    }
    weights
}

/// A fitted [`EASE`].
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash"))
)]
pub struct FittedEASE<I> {
    /// The version of the saved format.
    #[cfg_attr(
        not(feature = "serde"),
        expect(dead_code, reason = "only saving and loading read it")
    )]
    format: Format,
    weights: ItemWeights<I>,
}

impl<I: Clone + Eq + Hash> Recommend<I> for FittedEASE<I> {
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
        let known = self.weights.items().find_all(history);
        self.weights
            .rank(known.iter().map(|&item| (item, 1.0)), &known)
    }

    fn score(&self, history: &[I], items: &[I]) -> Vec<Option<f64>> {
        let known = self.weights.items().find_all(history);
        self.weights
            .score(known.iter().map(|&item| (item, 1.0)), &known, items)
    }
}
