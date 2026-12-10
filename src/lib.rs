//! Recommender systems for Rust.
//!
//! **Early development:** every `0.0.x` release may break the API.
//!
//! [`Interactions`] hold who interacted with what. A model is two types: a config that [`Fit`]s
//! them, and the fitted model it returns, which can [`Recommend`].
//!
//! ```
//! use recommend::{Fit, Interactions, ItemKNN, Popularity, Recommend, evaluate};
//!
//! // Who watched what, oldest first.
//! let events = [
//!     ("ana", "alien"),
//!     ("ana", "dune"),
//!     ("ben", "alien"),
//!     ("ben", "dune"),
//!     ("cleo", "heat"),
//!     ("cleo", "ronin"),
//!     ("dan", "heat"),
//!     ("eve", "alien"),
//!     ("dan", "ronin"),
//!     ("eve", "dune"),
//! ];
//! let (past, recent) = events.split_at(8);
//! let train = Interactions::implicit(past.iter().copied());
//! let test = Interactions::implicit(recent.iter().copied());
//!
//! // For someone who has seen Heat. They needn't be in the data.
//! let model = ItemKNN::new().fit(&train)?;
//! assert_eq!(model.recommend(&["heat"], 10)[0].item, &"ronin");
//!
//! // Does it beat recommending whatever is popular?
//! let baseline = Popularity::new().fit(&train)?;
//! assert_eq!(evaluate(&model, &train, &test, 1)?.recall, 1.0);
//! assert_eq!(evaluate(&baseline, &train, &test, 1)?.recall, 0.5);
//! # Ok::<(), recommend::RecommendError>(())
//! ```
//!
//! For ratings, [`Bias`] and [`BiasedMF`] [`Predict`] what someone would rate an item, and
//! [`evaluate_ratings`] measures how close they get.
//!
//! Histories are oldest first. [`NextItem`] uses that order to predict what comes next, and
//! [`evaluate_next`] measures it, on each user's last items from
//! [`split_last`](Interactions::split_last).
//!
//! [`FittedALS::with_new_items`] adds items nobody has chosen yet, from tags such as genres.
//! [`evaluate_new_items`] measures how well they are recommended.
//!
//! # Tuning
//!
//! Choose settings on a validation set held out of the training data, never on the test data: the
//! best of many tries on the test data looks better than it is. Hold out each user's last item
//! twice, try each setting, then fit the winner on all of the training data for the final score.
//!
//! ```
//! use recommend::{Fit, Interactions, RP3beta, evaluate};
//!
//! // Two crowds: one watches horror, the other musicals. Oldest first.
//! let histories = [
//!     ("ana", ["alien", "it", "saw", "jaws"]),
//!     ("ben", ["it", "alien", "jaws", "saw"]),
//!     ("cleo", ["saw", "jaws", "alien", "it"]),
//!     ("dan", ["grease", "cats", "annie", "hair"]),
//!     ("eve", ["cats", "hair", "grease", "annie"]),
//!     ("fay", ["annie", "grease", "hair", "cats"]),
//!     ("gus", ["alien", "grease", "jaws", "it"]),
//! ];
//! let data = Interactions::implicit(
//!     histories.iter().flat_map(|(user, items)| items.iter().map(move |item| (*user, *item))),
//! );
//! let (train, test) = data.split_last(1);
//! let (fit_on, validate_on) = train.split_last(1);
//!
//! let mut tried = Vec::new();
//! for beta in [0.0, 0.25, 0.5, 1.0] {
//!     let model = RP3beta::new().with_beta(beta).fit(&fit_on)?;
//!     tried.push((beta, evaluate(&model, &fit_on, &validate_on, 2)?));
//! }
//! let (beta, _) = tried
//!     .iter()
//!     .max_by(|(_, a), (_, b)| a.ndcg.total_cmp(&b.ndcg))
//!     .expect("at least one setting was tried");
//!
//! let model = RP3beta::new().with_beta(*beta).fit(&train)?;
//! let report = evaluate(&model, &train, &test, 2)?;
//! println!("beta {beta}: {report}");
//! # assert_eq!((*beta, report.recall, report.n_users), (1.0, 1.0, 7));
//! # Ok::<(), recommend::RecommendError>(())
//! ```
//!
//! Each setting is a full fit and evaluation, so try a few values far apart first, then look closer
//! around the best. With several settings, nest the loops or use `flat_map`.
//!
//! # People the model hasn't seen
//!
//! Models recommend from a history, so they work for people who weren't in the data they were
//! fitted on. To measure that, fit on some people and keep the others back. Each newcomer shows
//! the model their first items, and it has to find the rest.
//!
//! [`evaluate`] takes each person's history from its `train` argument, so pass it the rows the
//! model was fitted on with the newcomers' first items added. The popularity and novelty in the
//! report then count everyone.
//!
//! ```
//! use std::ops::Range;
//!
//! use recommend::{Fit, Interactions, RP3beta, evaluate};
//!
//! // Oldest first. The model will only see the first four people.
//! let histories = [
//!     ("ana", ["alien", "it", "saw", "jaws"]),
//!     ("ben", ["grease", "cats", "annie", "hair"]),
//!     ("cleo", ["saw", "jaws", "alien", "it"]),
//!     ("dan", ["cats", "hair", "grease", "annie"]),
//!     ("eve", ["it", "saw", "jaws", "alien"]),
//!     ("fay", ["hair", "annie", "cats", "grease"]),
//! ];
//! let (known, newcomers) = histories.split_at(4);
//! // Each person's items at these steps, as rows.
//! let rows = |people: &[(&'static str, [&'static str; 4])], steps: Range<usize>| -> Vec<_> {
//!     (people.iter())
//!         .flat_map(|(user, items)| items[steps.clone()].iter().map(move |item| (*user, *item)))
//!         .collect()
//! };
//!
//! let model = RP3beta::new().fit(&Interactions::implicit(rows(known, 0..4)))?;
//!
//! // Each newcomer shows their first two items.
//! let shown = Interactions::implicit(rows(known, 0..4).into_iter().chain(rows(newcomers, 0..2)));
//! let hidden = Interactions::implicit(rows(newcomers, 2..4));
//! let report = evaluate(&model, &shown, &hidden, 2)?;
//! assert_eq!((report.recall, report.n_users), (1.0, 2));
//! # Ok::<(), recommend::RecommendError>(())
//! ```
//!
//! # In production
//!
//! - [`rank`](Recommend::rank) is an iterator over everything a model suggests, best first. Use
//!   `filter` on it to leave out items, such as ones out of stock.
//! - [`score`](Recommend::score) gives a model's scores for items from elsewhere, such as search
//!   results, to put them in order.
//! - A history of one item gives what goes with it, for a "more like this" list. For
//!   [`ItemKNN`] and [`RP3beta`] these are the item's nearest neighbours, by similarity.
//! - [`with_fallback`](Recommend::with_fallback) carries on with another model when the first has no
//!   more, so newcomers get something too.
//! - A reference, `Box` or `Arc` of a model recommends as the model does. So a model chosen at run
//!   time, as a `Box<dyn Recommend<I>>`, can have a fallback, and an `Arc` can share one between
//!   threads.
//! - The `serde` feature saves fitted models, their settings and evaluation reports, and loads them
//!   again, in any format serde supports.
//!   Use a binary one for [`EASE`], whose weights are large. A saved model records the number of
//!   its format, and later versions keep loading it. Models saved by 0.0.12 or earlier have no
//!   number and have to be fitted again.

mod check;
mod error;
mod evaluate;
mod fallback;
mod feedback;
mod format;
mod ids;
mod interactions;
mod maths;
mod models;
mod scored;
mod traits;

pub use error::{RecommendError, Result};
pub use evaluate::{
    RankingReport, RatingReport, evaluate, evaluate_new_items, evaluate_next, evaluate_ratings,
};
pub use fallback::WithFallback;
pub use feedback::{Explicit, Feedback, Implicit};
pub use interactions::Interactions;
pub use models::als::{ALS, FittedALS};
pub use models::bias::{Bias, FittedBias};
pub use models::biased_mf::{BiasedMF, FittedBiasedMF};
pub use models::ease::{EASE, FittedEASE};
pub use models::item_knn::{FittedItemKNN, ItemKNN};
pub use models::next_item::{FittedNextItem, NextItem};
pub use models::popularity::{FittedPopularity, Popularity};
pub use models::rp3beta::{FittedRP3beta, RP3beta};
pub use traits::{Fit, Predict, Ranking, Recommend, Recommendation};

/// Compiles the README's example.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
