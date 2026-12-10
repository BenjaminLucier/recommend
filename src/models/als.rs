use crate::format::Format;
use std::hash::Hash;

use faer::linalg::matmul::matmul;
use faer::{Accum, ColMut, ColRef, Mat, MatRef, Par};
use rayon::prelude::*;

use crate::check::{at_least_one, not_empty, positive};
use crate::ids::Ids;
use crate::maths::cast::{as_f64, narrow};
use crate::maths::linear::{add_gram, solve};
use crate::maths::random::starting_factors;
use crate::models::new_items::{gather, guess_factors};
use crate::scored::{positive_ranking, positive_scores};
use crate::{Fit, Interactions, Ranking, Recommend, RecommendError, Result};

mod longest_first;

use longest_first::{LongestFirst, dot};

/// Learns a short list of numbers, called factors, for every user and item, so that people's
/// factors match those of the items they choose.
///
/// This is matrix factorisation for implicit feedback by alternating least squares, or iALS: Hu,
/// Koren and Volinsky (2008), with the penalty from Rendle et al., "Revisiting the Performance of
/// iALS on Item Recommendation Benchmarks" (2021). It makes this as small as it can, where `x` are
/// a user's factors, `y` an item's, and `c` how much a choice counts, `weight^weight_power`:
///
/// ```text
///   sum over what people chose    c * (1 - x·y)²
/// + unobserved_weight * sum over every user and item    (x·y)²
/// + l2 * sum over users    (their c added up + unobserved_weight * all items) * |x|²
/// + l2 * sum over items    (their c added up + unobserved_weight * all users) * |y|²
/// ```
///
/// Weights come from [`Interactions::weighted`], or count repeats in [`Interactions::implicit`].
/// Without them, every `c` is 1.
///
/// The fitted model keeps only the items' factors. To recommend, it works out the best factors for
/// the history it is given, and an item's score is their product with the item's.
///
/// Only items with a score above 0 are recommended, and an empty history gets nothing. Ties go to
/// the item that appeared first in the data.
///
/// Use it when a catalogue is too big for [`EASE`](crate::EASE): its memory grows with the number
/// of items, not the square. Recommending scores every item, so that takes longer as they grow:
/// about 13 ms for 1.2 million items with 64 factors.
///
/// Fitting uses every core, through rayon's global thread pool. The same data, settings and
/// machine give the same model, however many cores there are.
///
/// ```
/// use recommend::{ALS, Fit, Interactions, Recommend};
///
/// let plays = Interactions::implicit([
///     ("ana", "alien"),
///     ("ana", "dune"),
///     ("ben", "alien"),
///     ("ben", "dune"),
///     ("cleo", "heat"),
///     ("cleo", "ronin"),
/// ]);
/// let model = ALS::new().with_n_factors(2).fit(&plays)?;
///
/// assert_eq!(model.recommend(&["alien"], 1)[0].item, &"dune");
/// # Ok::<(), recommend::RecommendError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default, deny_unknown_fields)
)]
pub struct ALS {
    n_factors: usize,
    n_iterations: usize,
    l2: f64,
    unobserved_weight: f64,
    weight_power: f64,
    seed: u64,
}

/// From how many items a ranking scores the longest items first and stops when the rest can't beat
/// them. Below this, scoring every item in one go is quicker.
const LONGEST_FIRST_FROM: usize = 10_000;

/// How much an interaction's weight counts, to begin with.
const WEIGHT_POWER: f64 = 0.5;

/// What a model pays for, besides missing what people chose.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Penalty {
    l2: f64,
    unobserved_weight: f64,
}

impl ALS {
    /// 64 factors, 8 iterations, an `l2` of 0.0003, an `unobserved_weight` of 0.1, a
    /// `weight_power` of 0.5 and a seed of 0.
    pub fn new() -> Self {
        Self {
            n_factors: 64,
            n_iterations: 8,
            l2: 0.0003,
            unobserved_weight: 0.1,
            weight_power: WEIGHT_POWER,
            seed: 0,
        }
    }

    /// How many factors each user and item has, at least 1. More can tell finer tastes apart, and
    /// take longer.
    #[must_use]
    pub fn with_n_factors(mut self, n_factors: usize) -> Self {
        self.n_factors = n_factors;
        self
    }

    /// How many times to update every user and then every item, at least 1.
    #[must_use]
    pub fn with_n_iterations(mut self, n_iterations: usize) -> Self {
        self.n_iterations = n_iterations;
        self
    }

    /// How strongly factors are pulled towards 0, above 0. Tune it together with
    /// [`with_unobserved_weight`](ALS::with_unobserved_weight).
    #[must_use]
    pub fn with_l2(mut self, l2: f64) -> Self {
        self.l2 = l2;
        self
    }

    /// How much an item someone didn't choose counts as a no, above 0 and at most 1. An item they
    /// chose counts as 1.
    ///
    /// The bigger the catalogue, the less it says that someone didn't choose an item. The defaults
    /// suit big ones. For up to tens of thousands of items, try 0.3 with an `l2` of 0.003.
    #[must_use]
    pub fn with_unobserved_weight(mut self, unobserved_weight: f64) -> Self {
        self.unobserved_weight = unobserved_weight;
        self
    }

    /// How much an interaction's weight counts, at least 0: it counts as `weight^weight_power` times
    /// an interaction with a weight of 1. At 0, weights are ignored.
    ///
    /// The square root, 0.5, makes something done four times count twice. On check-ins from
    /// Gowalla, where people go back to the same places, 0.5 to 1 found about 6% more than ignoring
    /// weights.
    ///
    /// A history given to recommend from has no weights: each item in it counts as 1.
    #[must_use]
    pub fn with_weight_power(mut self, weight_power: f64) -> Self {
        self.weight_power = weight_power;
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
        positive("l2", self.l2)?;
        if !(self.weight_power.is_finite() && self.weight_power >= 0.0) {
            return Err(RecommendError::InvalidParameter {
                name: "weight_power",
                reason: "must be finite and at least 0",
            });
        }
        let unobserved_weight = self.unobserved_weight;
        if !(unobserved_weight > 0.0 && unobserved_weight <= 1.0) {
            return Err(RecommendError::InvalidParameter {
                name: "unobserved_weight",
                reason: "must be above 0 and at most 1",
            });
        }
        Ok(())
    }
}

impl Default for ALS {
    fn default() -> Self {
        Self::new()
    }
}

impl<U, I: Clone> Fit<Interactions<U, I>> for ALS {
    type Fitted = FittedALS<I>;

    /// # Errors
    ///
    /// Besides the usual ones, `InvalidParameter` if `l2` is so small or large that the numbers
    /// break down.
    fn fit(&self, data: &Interactions<U, I>) -> Result<FittedALS<I>> {
        self.check()?;
        not_empty(data)?;
        let items_of: Vec<&[usize]> = data.item_numbers_by_user().collect();
        let users_of = data.users_by_item();
        let confidence = |weights: &[f64]| -> Vec<f64> {
            let power = self.weight_power;
            weights.iter().map(|weight| weight.powf(power)).collect()
        };
        let items_confidence: Vec<Vec<f64>> = data.values_by_user().map(confidence).collect();
        let users_confidence: Vec<Vec<f64>> = data
            .values_by_item()
            .iter()
            .map(|w| confidence(w))
            .collect();

        let start = starting_factors(self.n_factors, self.seed).map(narrow);
        let start = start.take(data.n_items() * self.n_factors).collect();
        let penalty = Penalty {
            l2: self.l2,
            unobserved_weight: self.unobserved_weight,
        };
        let mut items = Factors::new(start, self.n_factors, penalty);
        for _ in 0..self.n_iterations {
            let updated = items
                .solve_all(&items_of, &items_confidence)
                .and_then(|users| users.solve_all(&users_of, &users_confidence));
            items = updated.ok_or(RecommendError::InvalidParameter {
                name: "l2",
                reason: "is too small or too large for this data",
            })?;
        }
        Ok(FittedALS::new(data.item_ids().clone(), items))
    }
}

/// The factors of every item, or of every user, ready to work out the other side's.
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "SavedFactors")
)]
struct Factors {
    /// How many factors are in a row.
    width: usize,
    /// One row after another.
    rows: Vec<f32>,
    penalty: Penalty,
    /// `unobserved_weight * rowsᵀ rows`, the part of the equations that is the same for everyone.
    /// Only the lower triangle is filled in.
    #[cfg_attr(feature = "serde", serde(skip_serializing))]
    shared: Mat<f64>,
}

/// Saved [`Factors`], before they are checked. `shared` follows from the rest.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct SavedFactors {
    width: usize,
    rows: Vec<f32>,
    penalty: Penalty,
}

#[cfg(feature = "serde")]
impl TryFrom<SavedFactors> for Factors {
    type Error = &'static str;

    fn try_from(saved: SavedFactors) -> Result<Self, &'static str> {
        if saved.width == 0
            || saved.rows.is_empty()
            || !saved.rows.len().is_multiple_of(saved.width)
        {
            return Err("the factors don't come in whole rows");
        }
        Ok(Self::new(saved.rows, saved.width, saved.penalty))
    }
}

impl Factors {
    fn new(rows: Vec<f32>, width: usize, penalty: Penalty) -> Self {
        // In blocks of a fixed size, added up in order, so the number of cores changes nothing.
        let blocks: Vec<Mat<f64>> = rows
            .par_chunks(4096 * width)
            .map(|block| {
                let block: Vec<f64> = block.iter().copied().map(f64::from).collect();
                let mut gram = Mat::zeros(width, width);
                add_gram(&mut gram, &block, penalty.unobserved_weight);
                gram
            })
            .collect();
        let mut shared = Mat::zeros(width, width);
        for block in &blocks {
            shared += block;
        }
        Self {
            width,
            rows,
            penalty,
            shared,
        }
    }

    /// The other side's factors. `chosen` has, for each of them, the rows it goes with, and
    /// `confidence` how much each counts.
    fn solve_all(
        &self,
        chosen: &[impl AsRef<[usize]> + Sync],
        confidence: &[Vec<f64>],
    ) -> Option<Self> {
        let mut rows = vec![0.0; chosen.len() * self.width];
        rows.par_chunks_mut(self.width)
            .zip(chosen)
            .zip(confidence)
            .try_for_each(|((row, chosen), confidence)| {
                row.copy_from_slice(&self.solve(chosen.as_ref(), confidence)?);
                Some(())
            })?;
        Some(Self::new(rows, self.width, self.penalty))
    }

    /// The best factors for someone who chose these rows, each counting as much as its
    /// `confidence`, or `None` if rounding errors or overflow get in the way. With `Y` the chosen
    /// rows and `C` their confidences on a diagonal, they are the `x` in
    ///
    /// ```text
    /// (YᵀCY + shared + l2 * (sum of C + unobserved_weight * all) * I) x = sum of the rows of CY
    /// ```
    fn solve(&self, chosen: &[usize], confidence: &[f64]) -> Option<Vec<f32>> {
        let n = self.width;
        let mut rows = Vec::with_capacity(chosen.len() * n);
        let mut right = vec![0.0; n];
        for (&row, &confidence) in chosen.iter().zip(confidence) {
            let root = confidence.sqrt();
            let row = self.rows[row * n..][..n].iter().copied().map(f64::from);
            for (sum, value) in right.iter_mut().zip(row) {
                *sum += confidence * value;
                rows.push(root * value);
            }
        }
        let mut matrix = self.shared.clone();
        add_gram(&mut matrix, &rows, 1.0);
        let n_all = as_f64(self.n_rows());
        let total: f64 = confidence.iter().sum();
        let l2 = self.penalty.l2 * (total + self.penalty.unobserved_weight * n_all);
        for i in 0..n {
            matrix[(i, i)] += l2;
        }

        let solution = solve(matrix, right)?;
        let solution: Vec<f32> = solution.into_iter().map(narrow).collect();
        solution.iter().all(|x| x.is_finite()).then_some(solution)
    }

    fn n_rows(&self) -> usize {
        self.rows.len() / self.width
    }

    /// Every row's product with `other`.
    fn products(&self, other: &[f32]) -> Vec<f32> {
        let n_rows = self.n_rows();
        let mut products = vec![0.0; n_rows];
        matmul(
            ColMut::from_slice_mut(&mut products).as_mat_mut(),
            Accum::Replace,
            MatRef::from_row_major_slice(&self.rows, n_rows, self.width),
            ColRef::from_slice(other).as_mat(),
            1.0,
            Par::Seq,
        );
        products
    }
}

/// A fitted [`ALS`].
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        try_from = "SavedALS<I>",
        bound(deserialize = "I: serde::Deserialize<'de> + Clone + Eq + Hash")
    )
)]
pub struct FittedALS<I> {
    /// The version of the saved format.
    #[cfg_attr(
        not(feature = "serde"),
        expect(dead_code, reason = "only saving and loading read it")
    )]
    format: Format,
    items: Ids<I>,
    factors: Factors,
    /// Follows from the factors, for big catalogues only.
    #[cfg_attr(feature = "serde", serde(skip_serializing))]
    longest_first: Option<LongestFirst>,
}

/// A saved [`FittedALS`], before it is checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(bound = "I: serde::Deserialize<'de> + Clone + Eq + Hash")]
struct SavedALS<I> {
    #[expect(dead_code, reason = "loading checks it")]
    format: Format,
    items: Ids<I>,
    factors: Factors,
}

#[cfg(feature = "serde")]
impl<I> TryFrom<SavedALS<I>> for FittedALS<I> {
    type Error = &'static str;

    fn try_from(saved: SavedALS<I>) -> Result<Self, &'static str> {
        if saved.factors.n_rows() != saved.items.as_slice().len() {
            return Err("the factors don't match the items");
        }
        Ok(Self::new(saved.items, saved.factors))
    }
}

impl<I: Clone + Eq + Hash> FittedALS<I> {
    /// Adds items nobody has chosen yet, from tags such as a film's genres and director.
    ///
    /// Give the tags of your whole catalogue. The items the model knows teach it what each tag says
    /// about taste, and the rest are added. They are then recommended like any other, and count in
    /// histories. There is no need to fit again.
    ///
    /// ```
    /// use recommend::{ALS, Fit, Interactions, Recommend};
    ///
    /// let plays = Interactions::implicit([
    ///     ("ana", "alien"),
    ///     ("ana", "dune"),
    ///     ("ben", "alien"),
    ///     ("ben", "dune"),
    ///     ("cleo", "heat"),
    ///     ("cleo", "ronin"),
    /// ]);
    /// let model = ALS::new().with_n_factors(2).fit(&plays)?;
    ///
    /// let model = model.with_new_items([
    ///     ("alien", vec!["sci-fi", "horror"]),
    ///     ("dune", vec!["sci-fi"]),
    ///     ("heat", vec!["crime"]),
    ///     ("ronin", vec!["crime"]),
    ///     ("arrival", vec!["sci-fi"]), // Nobody has played it yet.
    /// ])?;
    /// let for_you = model.recommend(&["alien", "dune"], 1);
    /// assert_eq!(for_you[0].item, &"arrival");
    /// # Ok::<(), recommend::RecommendError>(())
    /// ```
    ///
    /// New items seldom reach the top of a list, because little is known about them. To make sure
    /// people see some, give them a place of their own: `model.rank(&history)` with a `filter` that
    /// keeps the new ones. [`evaluate_new_items`](crate::evaluate_new_items) measures that list.
    ///
    /// The more the tags say, the better. Genres alone are a weak guide.
    ///
    /// - A new item is only added if it shares a tag with an item the model knows.
    /// - An item given twice gets both lots of tags, and repeated tags count once.
    /// - Later calls treat added items as known. To update their tags, start from the model as it
    ///   was fitted.
    ///
    /// # Errors
    ///
    /// `InvalidParameter` if no item the model knows has a tag.
    pub fn with_new_items<T, S>(self, tags: impl IntoIterator<Item = (I, S)>) -> Result<Self>
    where
        T: Clone + Eq + Hash,
        S: IntoIterator<Item = T>,
    {
        let Self {
            mut items, factors, ..
        } = self;
        let (tagged, tags) = gather(tags);

        let width = factors.width;
        let mut tag_ids = Ids::new();
        let mut known = Vec::new();
        let mut known_factors = Vec::new();
        for (item, tags) in tagged.as_slice().iter().zip(&tags) {
            if let Some(number) = items.find(item) {
                for tag in tags {
                    tag_ids.number(tag.clone());
                }
                known.push(tag_ids.find_all(tags));
                let row = &factors.rows[number * width..][..width];
                known_factors.extend(row.iter().copied().map(f64::from));
            }
        }
        let n_tags = tag_ids.as_slice().len();
        if n_tags == 0 {
            return Err(RecommendError::InvalidParameter {
                name: "tags",
                reason: "must include tags for items the model knows",
            });
        }

        let mut new = Vec::new();
        for (item, tags) in tagged.as_slice().iter().zip(&tags) {
            let tags = tag_ids.find_all(tags);
            if items.find(item).is_none() && !tags.is_empty() {
                items.number(item.clone());
                new.push(tags);
            }
        }
        let mut rows = factors.rows;
        let guesses = guess_factors(&known, &known_factors, width, n_tags, &new);
        rows.extend(guesses.into_iter().map(narrow));
        Ok(Self::new(items, Factors::new(rows, width, factors.penalty)))
    }
}

impl<I: Clone + Eq + Hash> Recommend<I> for FittedALS<I> {
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
        let known = self.items.find_all(history);
        let Some(user) = self.user_factors(&known) else {
            return Box::new(std::iter::empty());
        };
        let items = self.items.as_slice();
        match &self.longest_first {
            Some(longest_first) => longest_first.rank(&self.factors.rows, user, known, items),
            None => positive_ranking(self.products(&user, &known), items),
        }
    }

    fn score(&self, history: &[I], items: &[I]) -> Vec<Option<f64>> {
        match self.scores(history) {
            Some(scores) => positive_scores(&scores, &self.items, items),
            None => vec![None; items.len()],
        }
    }
}

impl<I> FittedALS<I> {
    fn new(items: Ids<I>, factors: Factors) -> Self {
        let big = factors.n_rows() >= LONGEST_FIRST_FROM;
        let longest_first = big.then(|| LongestFirst::new(&factors.rows, factors.width));
        Self {
            format: Format,
            items,
            factors,
            longest_first,
        }
    }

    /// Every item's product with the user's factors, and 0 for the `known` items. Worked out as
    /// [`LongestFirst`] does when there is one, so a ranking and its scores agree exactly.
    fn products(&self, user: &[f32], known: &[usize]) -> Vec<f32> {
        let mut products = match self.longest_first {
            Some(_) => (self.factors.rows.chunks_exact(self.factors.width))
                .map(|row| dot(row, user))
                .collect(),
            None => self.factors.products(user),
        };
        for &item in known {
            products[item] = 0.0;
        }
        products
    }

    /// The factors of someone who chose these items, by number. `None` if there are none, which
    /// gets nothing.
    fn user_factors(&self, known: &[usize]) -> Option<Vec<f32>> {
        if known.is_empty() {
            return None;
        }
        // Fitting solved the same equations for everyone in the data, so this failing is next to
        // impossible. If it does, there is nothing to suggest.
        self.factors.solve(known, &vec![1.0; known.len()])
    }
}

impl<I: Clone + Eq + Hash> FittedALS<I> {
    /// Every item's score for this history, and 0 for the ones in it. `None` if the history has no
    /// known items, which gets nothing.
    fn scores(&self, history: &[I]) -> Option<Vec<f32>> {
        let known = self.items.find_all(history);
        let user = self.user_factors(&known)?;
        Some(self.products(&user, &known))
    }
}
