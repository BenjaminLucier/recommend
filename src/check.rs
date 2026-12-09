//! Checks that settings and data are usable, with the same errors for every model.

use crate::{Feedback, Interactions, RecommendError, Result};

/// `value` is finite and above 0.
pub(crate) fn positive(name: &'static str, value: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(RecommendError::InvalidParameter {
            name,
            reason: "must be finite and above 0",
        })
    }
}

/// `value` is at least 1.
pub(crate) fn at_least_one(name: &'static str, value: usize) -> Result<()> {
    if value >= 1 {
        Ok(())
    } else {
        Err(RecommendError::InvalidParameter {
            name,
            reason: "must be at least 1",
        })
    }
}

/// There is something to fit on.
pub(crate) fn not_empty<U, I, F: Feedback>(data: &Interactions<U, I, F>) -> Result<()> {
    if data.n_interactions() == 0 {
        Err(RecommendError::EmptyInput)
    } else {
        Ok(())
    }
}

/// A model whose memory grows with the square of the items can take them all.
pub(crate) fn fits(n_items: usize, max_items: usize) -> Result<()> {
    if n_items > max_items {
        Err(RecommendError::TooManyItems { n_items, max_items })
    } else {
        Ok(())
    }
}
