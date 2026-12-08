use crate::{Result, WithFallback};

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
///
/// A model of your own only has to implement [`rank`](Recommend::rank).
pub trait Recommend<I> {
    /// Everything the model suggests for someone with this history, best first.
    ///
    /// Items in the history are never recommended. Ones the model doesn't know are ignored, and
    /// repeats count once.
    ///
    /// It is an iterator, so `filter` leaves out items, `skip` gets the next page and `take` sets
    /// how many:
    ///
    /// ```
    /// use recommend::{Fit, Interactions, Popularity, Recommend};
    ///
    /// let sales = Interactions::implicit([("ana", "tea"), ("ben", "tea"), ("ben", "mug")]);
    /// let model = Popularity::new().fit(&sales)?;
    ///
    /// let in_stock = ["mug"];
    /// let mut best = model.rank(&[]).filter(|r| in_stock.contains(r.item)).take(10);
    /// assert_eq!(best.next().unwrap().item, &"mug");
    /// # Ok::<(), recommend::RecommendError>(())
    /// ```
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I>;

    /// The best `k` items for someone with this history, best first: the start of
    /// [`rank`](Recommend::rank).
    ///
    /// There are fewer than `k` results, or none, when the model has nothing more to suggest.
    fn recommend(&self, history: &[I], k: usize) -> Vec<Recommendation<'_, I>> {
        self.rank(history).take(k).collect()
    }

    /// Carries on with another model's recommendations when this one has no more, so that people
    /// with little or no history get some too.
    ///
    /// The fallback's items always come after this model's. Their scores are lowered to match, so
    /// the list is still best first.
    ///
    /// ```
    /// use recommend::{Fit, Interactions, ItemKNN, Popularity, Recommend};
    ///
    /// let plays = Interactions::implicit([("ana", "dune"), ("ana", "alien"), ("ben", "heat")]);
    /// let popular = Popularity::new().fit(&plays)?;
    /// let model = ItemKNN::new().fit(&plays)?.with_fallback(popular);
    ///
    /// // Alien goes with Dune. Heat is there to fill the list.
    /// let items: Vec<_> = model.recommend(&["dune"], 2).iter().map(|r| *r.item).collect();
    /// assert_eq!(items, ["alien", "heat"]);
    /// // ItemKNN has nothing for a newcomer.
    /// assert_eq!(model.recommend(&[], 2).len(), 2);
    /// # Ok::<(), recommend::RecommendError>(())
    /// ```
    fn with_fallback<F>(self, fallback: F) -> WithFallback<Self, F>
    where
        Self: Sized,
        F: Recommend<I>,
    {
        WithFallback::new(self, fallback)
    }
}

/// Recommendations, best first, each found when it is asked for. From [`Recommend::rank`].
pub type Ranking<'a, I> = Box<dyn Iterator<Item = Recommendation<'a, I>> + 'a>;

/// An item and how strongly it is recommended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Recommendation<'a, I> {
    /// The item.
    pub item: &'a I,
    /// Higher is better. Only comparable with scores from the same call.
    pub score: f64,
}
