use std::collections::HashSet;
use std::hash::Hash;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::solve::solve_in_place;
use faer::{Mat, Par, Spec};
use rayon::prelude::*;

use crate::ids::Ids;
use crate::scored::positive_ranking;
use crate::{Fit, Interactions, Ranking, Recommend, RecommendError, Result};

/// Learns what people choose next, from the items they chose just before.
///
/// Order matters to it: the last few items in a history count most. On `MovieLens` 1M, with each
/// person's last film held out, it puts that film in the top 10 almost three times as often as
/// [`EASE`](crate::EASE), which ignores order.
///
/// It is the transition part of SLIST, from Choi et al., "Session-aware Linear Item-Item Models
/// for Session-based Recommendation" (2021). Every step of every history is an example: the items
/// before it, each weighted by how recent it was, and the item chosen. It finds the item-by-item
/// weights that predict the chosen item best:
///
/// ```text
/// recency(k steps back) = exp(-k / decay), for k = 0, 1, 2, ..., up to 5 * decay
/// weights = argmin  sum over steps |chosen - recency-weighted items before · W|²  +  l2 |W|²
/// ```
///
/// A recommendation's score is the sum of the weights from the recent items in the history to it,
/// weighted the same way. Only items with a score above 0 are recommended. Ties go to the item that
/// appeared first in the data.
///
/// Give each person's items oldest first, in [`Interactions`] and in the history. An item chosen
/// twice counts once, where it first appears in the data and where it last appears in a history.
///
/// # Size
///
/// Like `EASE`, it is for catalogues of up to tens of thousands of items. For `n` items, fitting
/// takes time that grows with `n³` and about `20 n²` bytes of memory, and the fitted model keeps
/// `4 n²`. Larger catalogues than 20,000 items are refused unless you raise
/// [`with_max_items`](NextItem::with_max_items).
///
/// Fitting uses every core, through rayon's global thread pool.
///
/// ```
/// use recommend::{Fit, Interactions, NextItem, Recommend};
///
/// // Oldest first: people watch the first film, then the second, then the third.
/// let plays = Interactions::implicit([
///     ("ana", "alien"),
///     ("ana", "aliens"),
///     ("ana", "alien 3"),
///     ("ben", "alien"),
///     ("ben", "aliens"),
/// ]);
/// let model = NextItem::new().with_l2(0.1).fit(&plays)?;
///
/// assert_eq!(model.recommend(&["alien", "aliens"], 1)[0].item, &"alien 3");
/// # Ok::<(), recommend::RecommendError>(())
/// ```
#[derive(Debug, Clone)]
pub struct NextItem {
    l2: f64,
    decay: f64,
    max_items: usize,
}

impl NextItem {
    /// An `l2` of 300, a `decay` of 5 and at most 20,000 items.
    pub fn new() -> Self {
        Self {
            l2: 300.0,
            decay: 5.0,
            max_items: 20_000,
        }
    }

    /// How strongly weights are pulled towards 0, above 0.
    ///
    /// It is measured in steps: links seen in far fewer steps than this count for little. Try 100
    /// to 1,000, and less for small data.
    #[must_use]
    pub fn with_l2(mut self, l2: f64) -> Self {
        self.l2 = l2;
        self
    }

    /// How quickly older items stop counting, above 0: an item `k` steps back counts
    /// `exp(-k / decay)` as much as the last. Items more than `5 * decay` steps back don't count.
    ///
    /// Raise it where a session is long and slow, lower it where the last click is what matters.
    /// From 3 to 5 did about as well on `MovieLens`.
    #[must_use]
    pub fn with_decay(mut self, decay: f64) -> Self {
        self.decay = decay;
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

impl Default for NextItem {
    fn default() -> Self {
        Self::new()
    }
}

/// How the weights of older items fall.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Recency {
    /// How much an item counts compared with the one after it.
    ratio: f64,
    /// How many recent items count.
    window: usize,
}

impl Recency {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "decay is finite and above 0, and the result is capped"
    )]
    fn new(decay: f64) -> Self {
        Self {
            ratio: (-1.0 / decay).exp(),
            window: (5.0 * decay).ceil().clamp(1.0, 1e6) as usize,
        }
    }

    /// The sum over steps of the product of two items' weights, `apart` steps apart, which are in
    /// `steps` examples together.
    fn together(self, apart: usize, steps: usize) -> f64 {
        let squared = self.ratio * self.ratio;
        let apart = self.ratio.powi(i32::try_from(apart).unwrap_or(i32::MAX));
        let steps = i32::try_from(steps).unwrap_or(i32::MAX);
        if squared < 1.0 {
            apart * (1.0 - squared.powi(steps)) / (1.0 - squared)
        } else {
            apart * f64::from(steps)
        }
    }
}

impl<U, I: Clone> Fit<Interactions<U, I>> for NextItem {
    type Fitted = FittedNextItem<I>;

    /// # Errors
    ///
    /// Besides the usual ones, `TooManyItems` above `max_items`, and `InvalidParameter` if `l2` is
    /// so small that rounding errors swamp it.
    fn fit(&self, data: &Interactions<U, I>) -> Result<FittedNextItem<I>> {
        let (name, reason) = if !(self.l2.is_finite() && self.l2 > 0.0) {
            ("l2", "must be finite and above 0")
        } else if !(self.decay.is_finite() && self.decay > 0.0) {
            ("decay", "must be finite and above 0")
        } else {
            ("", "")
        };
        if !name.is_empty() {
            return Err(RecommendError::InvalidParameter { name, reason });
        }
        if data.n_interactions() == 0 {
            return Err(RecommendError::EmptyInput);
        }
        let n = data.n_items();
        if n > self.max_items {
            return Err(RecommendError::TooManyItems {
                n_items: n,
                max_items: self.max_items,
            });
        }

        let recency = Recency::new(self.decay);
        let histories: Vec<&[usize]> = data.item_numbers_by_user().collect();
        let mut chosen_at = vec![Vec::new(); n];
        for (user, history) in histories.iter().enumerate() {
            for (position, &item) in history.iter().enumerate() {
                chosen_at[item].push((user, position));
            }
        }

        // `gram` is `SᵀS` and column `i` of `next` is row `i` of `SᵀT`, where each row of `S` holds
        // the weighted items before a step and `T` the item chosen at it.
        let mut gram = Mat::<f64>::zeros(n, n);
        let mut next = Mat::<f64>::zeros(n, n);
        let columns = gram.par_col_chunks_mut(1).zip(next.par_col_chunks_mut(1));
        columns
            .enumerate()
            .for_each(|(item, (mut gram, mut next))| {
                let gram = gram
                    .as_mut()
                    .col_mut(0)
                    .try_as_col_major_mut()
                    .expect("contiguous");
                let next = next
                    .as_mut()
                    .col_mut(0)
                    .try_as_col_major_mut()
                    .expect("contiguous");
                let (gram, next) = (gram.as_slice_mut(), next.as_slice_mut());
                for &(user, position) in &chosen_at[item] {
                    let history = histories[user];
                    // The steps this item is an example for: the next `window`, within the history.
                    let last_step = (position + recency.window).min(history.len() - 1);
                    let mut weight = 1.0;
                    for &later in history.get(position + 1..=last_step).unwrap_or_default() {
                        next[later] += weight;
                        weight *= recency.ratio;
                    }
                    let first = position.saturating_sub(recency.window - 1);
                    for (other_position, &other) in history.iter().enumerate().skip(first) {
                        if other_position > position + recency.window - 1 {
                            break;
                        }
                        let (early, late) = if other_position < position {
                            (other_position, position)
                        } else {
                            (position, other_position)
                        };
                        let steps = (early + recency.window).min(history.len() - 1);
                        if other >= item && steps > late {
                            gram[other] += recency.together(late - early, steps - late);
                        }
                    }
                }
            });
        for item in 0..n {
            gram[(item, item)] += self.l2;
        }

        let weights = solve_all(gram, next).ok_or(RecommendError::InvalidParameter {
            name: "l2",
            reason: "is too small for this data",
        })?;
        Ok(FittedNextItem {
            items: data.item_ids().clone(),
            weights,
            recency,
        })
    }
}

/// `matrix⁻¹ rightᵀ`, transposed, so that row `i` is in column `i` of `right`. Row by row, as `f32`.
/// `None` if `matrix` isn't symmetric positive definite.
fn solve_all(mut matrix: Mat<f64>, mut right: Mat<f64>) -> Option<Vec<f32>> {
    let n = matrix.nrows();
    let par = Par::rayon(0);
    let scratch = cholesky_in_place_scratch::<f64>(n, par, Spec::default());
    let mut memory = MemBuffer::new(scratch);
    let stack = MemStack::new(&mut memory);
    cholesky_in_place(
        matrix.as_mut(),
        LltRegularization::default(),
        par,
        stack,
        Spec::default(),
    )
    .ok()?;
    solve_in_place(matrix.as_ref(), right.as_mut().transpose_mut(), par, stack);
    drop(matrix);
    let weights: Vec<f32> = (0..n)
        .flat_map(|row| {
            right
                .col_as_slice(row)
                .iter()
                .copied()
                .map(narrow)
                .collect::<Vec<_>>()
        })
        .collect();
    weights.iter().all(|w| w.is_finite()).then_some(weights)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "f32 halves the model's size, and its 7 digits are plenty for ranking"
)]
fn narrow(value: f64) -> f32 {
    value as f32
}

/// A fitted [`NextItem`].
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "SavedNextItem<I>",
        bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash")
    )
)]
pub struct FittedNextItem<I> {
    items: Ids<I>,
    /// Row `i` is what having chosen item `i` most recently adds to every item's score.
    weights: Vec<f32>,
    recency: Recency,
}

/// A saved [`FittedNextItem`], before it is checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(bound = "I: serde::Deserialize<'de> + Clone + Eq + Hash")]
struct SavedNextItem<I> {
    items: Ids<I>,
    weights: Vec<f32>,
    recency: Recency,
}

#[cfg(feature = "serde")]
impl<I> TryFrom<SavedNextItem<I>> for FittedNextItem<I> {
    type Error = &'static str;

    fn try_from(saved: SavedNextItem<I>) -> Result<Self, &'static str> {
        let n_items = saved.items.as_slice().len();
        if n_items.checked_mul(n_items) != Some(saved.weights.len()) {
            return Err("the weights don't match the items");
        }
        if !((0.0..1.0).contains(&saved.recency.ratio) && saved.recency.window > 0) {
            return Err("the recency is out of range");
        }
        Ok(Self {
            items: saved.items,
            weights: saved.weights,
            recency: saved.recency,
        })
    }
}

impl<I: Clone + Eq + Hash> Recommend<I> for FittedNextItem<I> {
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
        let items = self.items.as_slice();
        let mut seen = HashSet::new();
        let known = history
            .iter()
            .rev()
            .filter_map(|item| self.items.find(item));
        let latest_first: Vec<usize> = known.filter(|&item| seen.insert(item)).collect();

        let mut scores = vec![0.0; items.len()];
        let mut weight = 1.0;
        for &item in latest_first.iter().take(self.recency.window) {
            let row = &self.weights[item * items.len()..][..items.len()];
            for (score, &value) in scores.iter_mut().zip(row) {
                *score += weight * f64::from(value);
            }
            weight *= self.recency.ratio;
        }
        for item in latest_first {
            scores[item] = 0.0;
        }
        positive_ranking(scores, items)
    }
}
