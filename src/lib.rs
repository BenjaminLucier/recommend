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

mod ease;
mod error;
mod evaluate;
mod feedback;
mod ids;
mod interactions;
mod item_knn;
mod popularity;
mod scored;
mod traits;

pub use ease::{EASE, FittedEASE};
pub use error::{RecommendError, Result};
pub use evaluate::{RankingReport, evaluate};
pub use feedback::{Explicit, Feedback, Implicit};
pub use interactions::Interactions;
pub use item_knn::{FittedItemKNN, ItemKNN};
pub use popularity::{FittedPopularity, Popularity};
pub use traits::{Fit, Recommend, Recommendation};

/// Compiles the README's example.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
