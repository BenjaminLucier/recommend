use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::Hash;

use rayon::prelude::*;

use crate::check::at_least_one;
use crate::maths::cast::as_f64;
use crate::{Explicit, Interactions, Predict, Recommend, RecommendError, Recommendation, Result};

/// Measures how well a model finds the items people went on to choose.
///
/// `train` is the data the model was fitted on and `test` is what happened next. For each user in
/// `test`, the model gets their history from `train` and recommends `k` items out of everything it
/// knows. Those are compared with the user's *relevant* items: the ones in `test` that are new to
/// them.
///
/// It uses every core, through rayon's global thread pool.
///
/// Split by time, as below, or with [`split_last`](Interactions::split_last). A random split lets
/// the model learn from the future.
///
/// ```
/// use recommend::{Fit, Interactions, Popularity, evaluate};
///
/// // Oldest first.
/// let events = [
///     ("ana", "dune"),
///     ("ben", "alien"),
///     ("cleo", "dune"),
///     ("cleo", "alien"),
///     ("ana", "alien"),
///     ("ben", "dune"),
/// ];
/// let (past, recent) = events.split_at(4);
/// let train = Interactions::implicit(past.iter().copied());
/// let test = Interactions::implicit(recent.iter().copied());
///
/// let model = Popularity::new().fit(&train)?;
/// let report = evaluate(&model, &train, &test, 10)?;
/// assert_eq!(
///     report.to_string(),
///     "recall@10 1.000, hit rate@10 1.000, NDCG@10 1.000, 2 items recommended, \
///      popularity 0.667, novelty 0.58 bits, concentration 0.000 (2 users, 0 skipped)"
/// );
/// # Ok::<(), recommend::RecommendError>(())
/// ```
///
/// # Who is skipped
///
/// Users with no history in `train`, and users with no relevant items. An item that isn't in
/// `train` is never relevant, because no model fitted on `train` could recommend it. So the scores
/// say nothing about new items. For people the model wasn't fitted on, see the
/// [crate docs](crate#people-the-model-hasnt-seen).
///
/// If a model can add new items, evaluate it before it does: each one it recommends here is a miss.
/// Use [`evaluate_new_items`] for those.
///
/// # Errors
///
/// `InvalidParameter` if `k` is 0, and `NothingToEvaluate` if every user is skipped.
pub fn evaluate<'d, U, I, M>(
    model: &M,
    train: &'d Interactions<U, I>,
    test: &'d Interactions<U, I>,
    k: usize,
) -> Result<RankingReport>
where
    U: Clone + Eq + Hash + Sync,
    I: Clone + Eq + Hash + Sync,
    M: Recommend<I> + Sync + ?Sized,
{
    let known: HashSet<&I> = train.items().iter().collect();
    let relevant = |history: &[I], next: Vec<&'d I>| {
        let fresh = |item: &&I| known.contains(*item) && !history.contains(item);
        next.into_iter().filter(fresh).collect()
    };
    score_lists(train, test, k, &known, relevant, |history| {
        model.recommend(history, k)
    })
}

/// Measures how well a model predicts the very next item each user chose.
///
/// Like [`evaluate`], but only each user's first item in `test` is relevant, so the hit rate, which
/// is the same as recall here, is the share of users whose next item was in the top `k`. Use it for
/// models where order matters, such as [`NextItem`](crate::NextItem).
///
/// Split by time: a common way is to hold out each user's last item, with
/// [`split_last`](Interactions::split_last).
///
/// ```
/// use recommend::{Fit, Interactions, NextItem, evaluate_next};
///
/// let train = Interactions::implicit([
///     ("ana", "alien"),
///     ("ana", "aliens"),
///     ("ana", "alien 3"),
///     ("ben", "alien"),
///     ("ben", "aliens"),
/// ]);
/// let test = Interactions::implicit([("ben", "alien 3"), ("ben", "heat")]);
///
/// let model = NextItem::new().with_l2(0.1).fit(&train)?;
/// assert_eq!(evaluate_next(&model, &train, &test, 1)?.hit_rate, 1.0);
/// # Ok::<(), recommend::RecommendError>(())
/// ```
///
/// Users with no history in `train` are skipped, and so are users whose next item isn't in `train`
/// or is already in their history.
///
/// # Errors
///
/// `InvalidParameter` if `k` is 0, and `NothingToEvaluate` if every user is skipped.
pub fn evaluate_next<'d, U, I, M>(
    model: &M,
    train: &'d Interactions<U, I>,
    test: &'d Interactions<U, I>,
    k: usize,
) -> Result<RankingReport>
where
    U: Clone + Eq + Hash + Sync,
    I: Clone + Eq + Hash + Sync,
    M: Recommend<I> + Sync + ?Sized,
{
    let known: HashSet<&I> = train.items().iter().collect();
    let relevant = |history: &[I], next: Vec<&'d I>| {
        let first = next.into_iter().next();
        let fresh = |item: &&I| known.contains(*item) && !history.contains(item);
        first.filter(fresh).into_iter().collect()
    };
    score_lists(train, test, k, &known, relevant, |history| {
        model.recommend(history, k)
    })
}

/// Measures how well a model recommends new items: the ones in `test` that aren't in `train`.
///
/// Like [`evaluate`], but only new items count. The model ranks everything it knows, and its `k`
/// best new items are compared with the new ones each user went on to choose.
///
/// The model needs to know the new items, as after
/// [`FittedALS::with_new_items`](crate::FittedALS::with_new_items). Give it every item that was
/// new, not only the ones people chose, or the scores come out too high.
///
/// ```
/// use recommend::{ALS, Fit, Interactions, evaluate_new_items};
///
/// let train = Interactions::implicit([
///     ("ana", "alien"),
///     ("ana", "dune"),
///     ("ben", "dune"),
///     ("ben", "alien"),
///     ("cleo", "heat"),
/// ]);
/// let test = Interactions::implicit([("ana", "arrival")]);
///
/// let model = ALS::new().with_n_factors(2).fit(&train)?.with_new_items([
///     ("alien", ["sci-fi"]),
///     ("dune", ["sci-fi"]),
///     ("heat", ["crime"]),
///     ("arrival", ["sci-fi"]),
///     ("sicario", ["crime"]),
/// ])?;
/// assert_eq!(evaluate_new_items(&model, &train, &test, 1)?.recall, 1.0);
/// # Ok::<(), recommend::RecommendError>(())
/// ```
///
/// Users with no history in `train`, or who chose no new items, are skipped.
///
/// # Errors
///
/// `InvalidParameter` if `k` is 0, and `NothingToEvaluate` if every user is skipped.
pub fn evaluate_new_items<'d, U, I, M>(
    model: &M,
    train: &'d Interactions<U, I>,
    test: &'d Interactions<U, I>,
    k: usize,
) -> Result<RankingReport>
where
    U: Clone + Eq + Hash + Sync,
    I: Clone + Eq + Hash + Sync,
    M: Recommend<I> + Sync + ?Sized,
{
    let known: HashSet<&I> = train.items().iter().collect();
    let relevant = |history: &[I], next: Vec<&'d I>| {
        let fresh = |item: &&I| !known.contains(*item) && !history.contains(item);
        next.into_iter().filter(fresh).collect()
    };
    let new: HashSet<&I> = test
        .items()
        .iter()
        .filter(|item| !known.contains(item))
        .collect();
    score_lists(train, test, k, &new, relevant, |history| {
        let ranking = model.rank(history);
        ranking
            .filter(|r| !known.contains(r.item))
            .take(k)
            .collect()
    })
}

/// Compares each user's list with their relevant items, picked from what they chose in `test`.
/// `catalogue` is what the lists could come from, besides anything they do recommend.
fn score_lists<'a, 'd, U, I>(
    train: &'d Interactions<U, I>,
    test: &'d Interactions<U, I>,
    k: usize,
    catalogue: &HashSet<&'d I>,
    relevant: impl Fn(&[I], Vec<&'d I>) -> Vec<&'d I> + Sync,
    list: impl Fn(&[I]) -> Vec<Recommendation<'a, I>> + Sync,
) -> Result<RankingReport>
where
    U: Clone + Eq + Hash + Sync,
    I: Clone + Eq + Hash + Sync + 'a,
{
    at_least_one("k", k)?;
    // The share of training users who chose each item.
    let n_train_users = as_f64(train.n_users());
    let popularity: HashMap<&I, f64> = (train.items().iter())
        .zip(train.users_by_item())
        .map(|(item, users)| (item, as_f64(users.len()) / n_train_users))
        .collect();
    let score = |user: &U| {
        let history: Vec<I> = train.history(user).into_iter().flatten().cloned().collect();
        let next: Vec<&I> = test.history(user).into_iter().flatten().collect();
        let mut relevant: HashSet<&I> = relevant(&history, next).into_iter().collect();
        if history.is_empty() || relevant.is_empty() {
            return None;
        }

        let n_relevant = relevant.len();
        let mut gain = 0.0;
        let mut items = Vec::with_capacity(k);
        for (rank, recommendation) in list(&history).into_iter().take(k).enumerate() {
            // Removing it means an item recommended twice is only found once.
            if relevant.remove(recommendation.item) {
                gain += discount(rank);
            }
            items.push(recommendation.item);
        }
        let n_found = n_relevant - relevant.len();
        let scores = [
            as_f64(n_found) / as_f64(n_relevant),
            if n_found > 0 { 1.0 } else { 0.0 },
            gain / (0..k.min(n_relevant)).map(discount).sum::<f64>(),
        ];
        Some((scores, items))
    };
    // Collected in user order before adding up, so the number of cores changes nothing.
    let lists: Vec<([f64; 3], Vec<&I>)> = test.users().par_iter().filter_map(score).collect();

    if lists.is_empty() {
        return Err(RecommendError::NothingToEvaluate);
    }
    let n_users = lists.len();
    let mean = |metric: usize| lists.iter().map(|s| s.0[metric]).sum::<f64>() / as_f64(n_users);
    let recommended = || lists.iter().flat_map(|(_, items)| items.iter().copied());
    let n_slots = recommended().count();
    let share = |item| popularity.get(item).copied().unwrap_or(0.0);
    let total: f64 = recommended().map(share).sum();
    // An item nobody in `train` chose counts as if one user had, so its novelty is finite.
    let bits = |item| -share(item).max(1.0 / n_train_users).log2();
    let novelty: f64 = recommended().map(bits).sum();
    let mut times: HashMap<&I, usize> = catalogue.iter().map(|&item| (item, 0)).collect();
    for item in recommended() {
        *times.entry(item).or_default() += 1;
    }
    let per_slot = |sum: f64| {
        if n_slots == 0 {
            0.0
        } else {
            sum / as_f64(n_slots)
        }
    };
    Ok(RankingReport {
        k,
        recall: mean(0),
        hit_rate: mean(1),
        ndcg: mean(2),
        n_recommended: times.values().filter(|&&n| n > 0).count(),
        popularity: per_slot(total),
        novelty: per_slot(novelty),
        concentration: gini(times.into_values().collect()),
        n_users,
        n_skipped: test.n_users() - n_users,
    })
}

/// How unevenly these counts are spread: 0 if they are all the same, 1 if one has everything.
fn gini(mut counts: Vec<usize>) -> f64 {
    counts.sort_unstable();
    let total: usize = counts.iter().sum();
    let n = as_f64(counts.len());
    if total == 0 || counts.len() < 2 {
        return 0.0;
    }
    let weighted: f64 = (counts.iter().enumerate())
        .map(|(rank, &count)| (2.0 * as_f64(rank + 1) - n - 1.0) * as_f64(count))
        .sum();
    weighted / ((n - 1.0) * as_f64(total))
}

/// What finding a relevant item at this rank is worth: 1 at the top (rank 0), then less and less.
fn discount(rank: usize) -> f64 {
    1.0 / (as_f64(rank) + 2.0).log2()
}

/// How good a model's recommendations were, from [`evaluate`].
///
/// Libraries define these metrics differently, so compare scores only with the same definitions.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct RankingReport {
    /// How many items were recommended to each user.
    pub k: usize,
    /// The share of a user's relevant items that were recommended, averaged over users.
    ///
    /// It divides by all of the user's relevant items, so it can't reach 1 for a user with more
    /// than `k`.
    pub recall: f64,
    /// The share of users with at least one relevant item among those recommended.
    pub hit_rate: f64,
    /// Normalised discounted cumulative gain, averaged over users: like recall, but finding an
    /// item near the top counts for more.
    ///
    /// An item found at rank `r`, counting from 1, is worth `1 / log2(r + 1)`. The total is divided
    /// by the best possible one, so 1 means the list couldn't be better.
    pub ndcg: f64,
    /// How many different items were recommended to at least one of the users scored.
    ///
    /// Out of the items in `train`, it is how much of the catalogue a model reaches. A model that
    /// recommends the same few hits to everyone reaches little of it.
    pub n_recommended: usize,
    /// How popular the recommended items were: the share of users in `train` who chose each one,
    /// averaged over every item recommended to the users scored. 0 if nothing was recommended.
    ///
    /// Lower means less obvious recommendations. It is always 0 from [`evaluate_new_items`], as
    /// nobody in `train` chose a new item.
    pub popularity: f64,
    /// How surprising the recommended items were, in bits: `-log2` of each one's popularity,
    /// averaged like it. 0 if nothing was recommended.
    ///
    /// It rewards the long tail more than [`popularity`](Self::popularity) does: an item chosen by
    /// 1 user in 1,024 is worth 10 bits, one chosen by half of them 1 bit. An item nobody in
    /// `train` chose counts as if one user had.
    pub novelty: f64,
    /// How unevenly recommendations were spread over the items they could come from, as a Gini
    /// index: 0 if every item was recommended equally often, 1 if one item got them all.
    ///
    /// The items are those in `train`, or for [`evaluate_new_items`] the new ones in `test`,
    /// and any others that were recommended. Unlike [`n_recommended`](Self::n_recommended), it
    /// tells a model that sends most of its recommendations to a few hits from one that spreads
    /// them out.
    pub concentration: f64,
    /// How many users were scored.
    pub n_users: usize,
    /// How many users in the test data were not.
    pub n_skipped: usize,
}

impl fmt::Display for RankingReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            k,
            recall,
            hit_rate,
            ndcg,
            n_recommended,
            popularity,
            novelty,
            concentration,
            n_users,
            n_skipped,
        } = self;
        let items = if *n_recommended == 1 { "item" } else { "items" };
        let users = if *n_users == 1 { "user" } else { "users" };
        write!(
            f,
            "recall@{k} {recall:.3}, hit rate@{k} {hit_rate:.3}, NDCG@{k} {ndcg:.3}, \
             {n_recommended} {items} recommended, popularity {popularity:.3}, \
             novelty {novelty:.2} bits, concentration {concentration:.3} \
             ({n_users} {users}, {n_skipped} skipped)"
        )
    }
}

/// Measures how close a model's predicted ratings are to the real ones.
///
/// `train` is the data the model was fitted on and `test` is what people rated next. For each user
/// in `test`, the model gets their ratings from `train` and predicts the ones in `test`. New users
/// and new items count too.
///
/// Compare the result with [`Bias`](crate::Bias)'s. It uses every core, through rayon's global
/// thread pool.
///
/// ```
/// use recommend::{Bias, Fit, Interactions, evaluate_ratings};
///
/// let train = Interactions::explicit([("ana", "dune", 5.0), ("ben", "dune", 3.0)])?;
/// let test = Interactions::explicit([("cleo", "dune", 5.0)])?;
///
/// // Cleo is new, so the model predicts the average, 4.
/// let model = Bias::new().fit(&train)?;
/// let report = evaluate_ratings(&model, &train, &test)?;
/// assert_eq!(report.to_string(), "RMSE 1.000, MAE 1.000 (1 ratings)");
/// # Ok::<(), recommend::RecommendError>(())
/// ```
///
/// # Errors
///
/// `NothingToEvaluate` if `test` is empty.
pub fn evaluate_ratings<U, I, M>(
    model: &M,
    train: &Interactions<U, I, Explicit>,
    test: &Interactions<U, I, Explicit>,
) -> Result<RatingReport>
where
    U: Clone + Eq + Hash + Sync,
    I: Clone + Eq + Hash + Sync,
    M: Predict<I> + Sync + ?Sized,
{
    let errors = |user: &U| {
        let given = train.ratings(user).into_iter().flatten();
        let given: Vec<(I, f64)> = given.map(|(item, rating)| (item.clone(), rating)).collect();
        let next = test.ratings(user).into_iter().flatten();
        let (items, ratings): (Vec<I>, Vec<f64>) =
            next.map(|(item, rating)| (item.clone(), rating)).unzip();
        let predicted = model.predict(&given, &items);
        let errors = predicted.iter().zip(&ratings).map(|(p, r)| p - r);
        errors.fold((0.0, 0.0), |(squared, absolute), error| {
            (squared + error * error, absolute + error.abs())
        })
    };
    // Collected in user order before adding up, so the number of cores changes nothing.
    let errors: Vec<(f64, f64)> = test.users().par_iter().map(errors).collect();

    let n_ratings = test.n_interactions();
    if n_ratings == 0 {
        return Err(RecommendError::NothingToEvaluate);
    }
    let squared: f64 = errors.iter().map(|(squared, _)| squared).sum();
    let absolute: f64 = errors.iter().map(|(_, absolute)| absolute).sum();
    Ok(RatingReport {
        rmse: (squared / as_f64(n_ratings)).sqrt(),
        mae: absolute / as_f64(n_ratings),
        n_ratings,
    })
}

/// How far off a model's predicted ratings were, from [`evaluate_ratings`].
///
/// Both are averages over ratings, so people who rate a lot count for more.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct RatingReport {
    /// Root mean squared error: how far off a prediction is, with big misses counting for more.
    pub rmse: f64,
    /// Mean absolute error: how far off a prediction is on average.
    pub mae: f64,
    /// How many ratings were predicted.
    pub n_ratings: usize,
}

impl fmt::Display for RatingReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            rmse,
            mae,
            n_ratings,
        } = self;
        write!(f, "RMSE {rmse:.3}, MAE {mae:.3} ({n_ratings} ratings)")
    }
}
