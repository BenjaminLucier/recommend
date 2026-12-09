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
//! # In production
//!
//! - [`rank`](Recommend::rank) is an iterator over everything a model suggests, best first. Use
//!   `filter` on it to leave out items, such as ones out of stock.
//! - [`score`](Recommend::score) gives a model's scores for items from elsewhere, such as search
//!   results, to put them in order.
//! - [`with_fallback`](Recommend::with_fallback) carries on with another model when the first has no
//!   more, so newcomers get something too.
//! - The `serde` feature saves fitted models and loads them again, in any format serde supports.
//!   Use a binary one for [`EASE`], whose weights are large. While this crate is `0.0.x`, load a
//!   model with the version that saved it.

mod check;
mod error;
mod evaluate;
mod fallback;
mod feedback;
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
