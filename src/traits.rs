use crate::Result;

/// Learns from data: implemented by a model's config.
///
/// `In` is what the model learns from. A model implements `Fit` only for the data it can use, so
/// anything else doesn't compile. [`Popularity`](crate::Popularity) counts what people did, and
/// ratings aren't that:
///
/// ```compile_fail,E0277
/// use recommend::{Fit, Interactions, Popularity};
///
/// let ratings = Interactions::explicit([("ana", "dune", 5.0)])?;
/// Popularity::new().fit(&ratings)?;
/// # Ok::<(), recommend::RecommendError>(())
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't be fitted on `{In}`",
    note = "check the kind of feedback: `Interactions::implicit` for what people did, \
            `Interactions::explicit` for ratings"
)]
pub trait Fit<In> {
    /// What fitting returns: the model that recommends.
    type Fitted;

    /// Learns from `data`, after checking the settings.
    ///
    /// # Errors
    ///
    /// `InvalidParameter` for a bad setting and `EmptyInput` for data with no interactions.
    fn fit(&self, data: &In) -> Result<Self::Fitted>;
}

/// Recommends from a history: the items someone has interacted with.
///
/// The person needn't be in the data the model was fitted on, so new users and today's activity
/// work without fitting again.
pub trait Recommend<I> {
    /// The best `k` items for someone with this history, best first.
    ///
    /// Items in the history are never recommended. Ones the model doesn't know are ignored, and
    /// repeats count once. There are fewer than `k` results, or none, when the model has nothing
    /// more to suggest.
    fn recommend(&self, history: &[I], k: usize) -> Vec<Recommendation<'_, I>>;
}

/// An item and how strongly it is recommended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Recommendation<'a, I> {
    /// The item.
    pub item: &'a I,
    /// Higher is better. Only comparable with scores from the same call.
    pub score: f64,
}
