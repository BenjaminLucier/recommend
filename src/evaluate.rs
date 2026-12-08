use std::collections::HashSet;
use std::fmt;
use std::hash::Hash;

use crate::{Interactions, Recommend, RecommendError, Result};

/// Measures how well a model finds the items people went on to choose.
///
/// `train` is the data the model was fitted on and `test` is what happened next. For each user in
/// `test`, the model gets their history from `train` and recommends `k` items out of everything it
/// knows. Those are compared with the user's *relevant* items: the ones in `test` that are new to
/// them.
///
/// Split by time, as below. A random split lets the model learn from the future.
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
/// assert_eq!(report.to_string(), "recall@10 1.000, NDCG@10 1.000 (2 users, 0 skipped)");
/// # Ok::<(), recommend::RecommendError>(())
/// ```
///
/// # Who is skipped
///
/// Users with no history in `train`, and users with no relevant items. An item that isn't in
/// `train` is never relevant, because no model fitted on `train` could recommend it. So the scores
/// say nothing about new users or new items.
///
/// # Errors
///
/// `InvalidParameter` if `k` is 0, and `NothingToEvaluate` if every user is skipped.
pub fn evaluate<U, I, M>(
    model: &M,
    train: &Interactions<U, I>,
    test: &Interactions<U, I>,
    k: usize,
) -> Result<RankingReport>
where
    U: Clone + Eq + Hash,
    I: Clone + Eq + Hash,
    M: Recommend<I> + ?Sized,
{
    if k == 0 {
        return Err(RecommendError::InvalidParameter {
            name: "k",
            reason: "must be at least 1",
        });
    }
    let known: HashSet<&I> = train.items().iter().collect();
    let mut recall = 0.0;
    let mut ndcg = 0.0;
    let mut n_users = 0_u32;
    let mut n_skipped = 0;

    for user in test.users() {
        let history: Vec<I> = train.history(user).into_iter().flatten().cloned().collect();
        let mut relevant: HashSet<&I> = test.history(user).into_iter().flatten().collect();
        relevant.retain(|item| known.contains(item) && !history.contains(item));
        if history.is_empty() || relevant.is_empty() {
            n_skipped += 1;
            continue;
        }

        let n_relevant = relevant.len();
        let mut gain = 0.0;
        for (rank, recommendation) in model.recommend(&history, k).iter().take(k).enumerate() {
            // Removing it means an item recommended twice is only found once.
            if relevant.remove(recommendation.item) {
                gain += discount(rank);
            }
        }
        let n_found = n_relevant - relevant.len();
        recall += as_f64(n_found) / as_f64(n_relevant);
        ndcg += gain / (0..k.min(n_relevant)).map(discount).sum::<f64>();
        n_users += 1;
    }

    if n_users == 0 {
        return Err(RecommendError::NothingToEvaluate);
    }
    Ok(RankingReport {
        k,
        recall: recall / f64::from(n_users),
        ndcg: ndcg / f64::from(n_users),
        n_users: n_users as usize,
        n_skipped,
    })
}

/// What finding a relevant item at this rank is worth: 1 at the top (rank 0), then less and less.
fn discount(rank: usize) -> f64 {
    1.0 / (as_f64(rank) + 2.0).log2()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "ranks and counts of items are far below 2^52, where f64 stops being exact"
)]
fn as_f64(count: usize) -> f64 {
    count as f64
}

/// How good a model's recommendations were, from [`evaluate`].
///
/// Libraries define these metrics differently, so compare scores only with the same definitions.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RankingReport {
    /// How many items were recommended to each user.
    pub k: usize,
    /// The share of a user's relevant items that were recommended, averaged over users.
    ///
    /// It divides by all of the user's relevant items, so it can't reach 1 for a user with more
    /// than `k`.
    pub recall: f64,
    /// Normalised discounted cumulative gain, averaged over users: like recall, but finding an
    /// item near the top counts for more.
    ///
    /// An item found at rank `r`, counting from 1, is worth `1 / log2(r + 1)`. The total is divided
    /// by the best possible one, so 1 means the list couldn't be better.
    pub ndcg: f64,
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
            ndcg,
            n_users,
            n_skipped,
        } = self;
        write!(
            f,
            "recall@{k} {recall:.3}, NDCG@{k} {ndcg:.3} ({n_users} users, {n_skipped} skipped)"
        )
    }
}
