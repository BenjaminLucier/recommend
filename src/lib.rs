//! Recommender systems for Rust.
//!
//! **Early development:** every `0.0.x` release may break the API.
//!
//! [`Interactions`] hold who interacted with what. A model is two types: a config that [`Fit`]s
//! them, and the fitted model it returns, which can [`Recommend`].
//!
//! ```
//! use recommend::{Fit, Interactions, Popularity, Recommend};
//!
//! let plays = Interactions::implicit([
//!     ("ana", "dune"),
//!     ("ben", "dune"),
//!     ("ben", "alien"),
//!     ("cleo", "alien"),
//!     ("cleo", "dune"),
//!     ("cleo", "heat"),
//! ]);
//! let model = Popularity::new().fit(&plays)?;
//!
//! // For someone who has seen Dune. They needn't be in the data.
//! let top = model.recommend(&["dune"], 10);
//! assert_eq!(top[0].item, &"alien");
//! # Ok::<(), recommend::RecommendError>(())
//! ```

mod error;
mod evaluate;
mod feedback;
mod ids;
mod interactions;
mod popularity;
mod traits;

pub use error::{RecommendError, Result};
pub use evaluate::{RankingReport, evaluate};
pub use feedback::{Explicit, Feedback, Implicit};
pub use interactions::Interactions;
pub use popularity::{FittedPopularity, Popularity};
pub use traits::{Fit, Recommend, Recommendation};

/// Compiles the README's example.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
