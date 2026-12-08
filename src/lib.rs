//! Recommender systems for Rust.
//!
//! **Early development:** every `0.0.x` release may break the API. Today the crate has its data
//! type, [`Interactions`]: who interacted with what, or who rated what.

mod error;
mod feedback;
mod ids;
mod interactions;

pub use error::{RecommendError, Result};
pub use feedback::{Explicit, Feedback, Implicit};
pub use interactions::Interactions;

/// Compiles the README's example.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
