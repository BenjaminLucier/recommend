/// Shorthand for a `Result` whose error is [`RecommendError`].
pub type Result<T, E = RecommendError> = std::result::Result<T, E>;

/// Every fallible operation in this crate returns this error.
///
/// Rows are positions in the input, counted from 0.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RecommendError {
    /// There are no interactions to learn from.
    #[error("no interactions to fit on")]
    EmptyInput,

    /// A rating that is NaN or infinite.
    #[error("non-finite rating {value} at row {row}")]
    NonFiniteRating {
        /// Where the rating is.
        row: usize,
        /// The rating.
        value: f64,
    },

    /// A user rated the same item twice, so there is no one rating to learn from.
    #[error("row {row} rates the same item for the same user as row {first_row}")]
    DuplicateRating {
        /// The second rating.
        row: usize,
        /// The first rating.
        first_row: usize,
    },
}
