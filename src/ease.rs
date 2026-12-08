use std::collections::HashSet;
use std::hash::Hash;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::matmul::triangular::{BlockStructure, matmul};
use faer::linalg::triangular_inverse::invert_lower_triangular;
use faer::{Accum, Mat, Par, Spec};

use crate::ids::Ids;
use crate::scored::{Scored, ranking};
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
#[derive(Debug, Clone)]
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
        if !(self.l2.is_finite() && self.l2 > 0.0) {
            return Err(RecommendError::InvalidParameter {
                name: "l2",
                reason: "must be finite and above 0",
            });
        }
        if data.n_interactions() == 0 {
            return Err(RecommendError::EmptyInput);
        }
        if data.n_items() > self.max_items {
            return Err(RecommendError::TooManyItems {
                n_items: data.n_items(),
                max_items: self.max_items,
            });
        }

        let mut gram = shared_users(data);
        for item in 0..data.n_items() {
            gram[(item, item)] += self.l2;
        }
        let inverse = invert(gram).ok_or(RecommendError::InvalidParameter {
            name: "l2",
            reason: "is too small for this data",
        })?;
        Ok(FittedEASE {
            items: data.item_ids().clone(),
            weights: weights(&inverse),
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

/// The inverse of a symmetric positive definite matrix, or `None` if it isn't one. Reads and writes
/// only the lower triangle.
///
/// With `matrix = L Lᵀ`, the inverse is `L⁻ᵀ L⁻¹`. faer's own `inverse` does the same with a third
/// matrix of this size; this one puts the result where `L` was.
fn invert(mut matrix: Mat<f64>) -> Option<Mat<f64>> {
    let n = matrix.nrows();
    let par = Par::rayon(0);
    let scratch = cholesky_in_place_scratch::<f64>(n, par, Spec::default());
    cholesky_in_place(
        matrix.as_mut(),
        LltRegularization::default(),
        par,
        MemStack::new(&mut MemBuffer::new(scratch)),
        Spec::default(),
    )
    .ok()?;
    let mut factor_inverse = Mat::zeros(n, n);
    invert_lower_triangular(factor_inverse.as_mut(), matrix.as_ref(), par);
    matmul(
        matrix.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        factor_inverse.transpose(),
        BlockStructure::TriangularUpper,
        factor_inverse.as_ref(),
        BlockStructure::TriangularLower,
        1.0,
        par,
    );
    Some(matrix)
}

/// `-P[i, j] / P[j, j]` row by row, with a diagonal of 0, from the lower triangle of `P`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "f32 halves the model's size, and its 7 digits are plenty for ranking"
)]
fn weights(inverse: &Mat<f64>) -> Vec<f32> {
    let n = inverse.nrows();
    let mut weights = vec![0.0; n * n];
    for a in 0..n {
        let column = inverse.col_as_slice(a);
        for b in a + 1..n {
            weights[b * n + a] = (-column[b] / column[a]) as f32;
            weights[a * n + b] = (-column[b] / inverse[(b, b)]) as f32;
        }
    }
    weights
}

/// A fitted [`EASE`].
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "SavedEASE<I>",
        bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash")
    )
)]
pub struct FittedEASE<I> {
    items: Ids<I>,
    /// Row `i` is what having item `i` adds to every item's score.
    weights: Vec<f32>,
}

/// A saved [`FittedEASE`], before it is checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(bound = "I: serde::Deserialize<'de> + Clone + Eq + Hash")]
struct SavedEASE<I> {
    items: Ids<I>,
    weights: Vec<f32>,
}

#[cfg(feature = "serde")]
impl<I> TryFrom<SavedEASE<I>> for FittedEASE<I> {
    type Error = &'static str;

    fn try_from(saved: SavedEASE<I>) -> Result<Self, &'static str> {
        let n_items = saved.items.as_slice().len();
        if n_items.checked_mul(n_items) != Some(saved.weights.len()) {
            return Err("the weights don't match the items");
        }
        Ok(Self {
            items: saved.items,
            weights: saved.weights,
        })
    }
}

impl<I: Clone + Eq + Hash> Recommend<I> for FittedEASE<I> {
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
        let items = self.items.as_slice();
        let mut seen = HashSet::new();
        let mut scores = vec![0.0; items.len()];
        for item in history.iter().filter_map(|item| self.items.find(item)) {
            if seen.insert(item) {
                let row = &self.weights[item * items.len()..][..items.len()];
                for (score, &weight) in scores.iter_mut().zip(row) {
                    *score += f64::from(weight);
                }
            }
        }
        let candidates = scores
            .into_iter()
            .enumerate()
            .filter(|&(item, score)| score > 0.0 && !seen.contains(&item))
            .map(|(item, score)| Scored { item, score });
        ranking(candidates.collect(), items)
    }
}
