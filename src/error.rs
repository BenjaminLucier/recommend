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

    /// A setting or argument outside its valid range.
    #[error("invalid {name}: {reason}")]
    InvalidParameter {
        /// The setting, as in `n_neighbors` for `with_n_neighbors`, or the argument.
        name: &'static str,
        /// What is required of it.
        reason: &'static str,
    },

    /// More items than the model is set to take, because its memory grows with their square.
    #[error("{n_items} items, but `max_items` is {max_items}")]
    TooManyItems {
        /// How many items the data has.
        n_items: usize,
        /// The most the model takes.
        max_items: usize,
    },

    /// No user in the test data could be scored, so there is nothing to average.
    #[error("no test user can be scored: none has a history and a new, known item to find")]
    NothingToEvaluate,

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
