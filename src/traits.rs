use std::collections::HashMap;
use std::hash::Hash;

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

    /// How strongly each of `items` is recommended for someone with this history, in the same
    /// order: its score in [`rank`](Recommend::rank), or `None` if `rank` doesn't list it.
    ///
    /// Use it to put items from elsewhere in order, such as search results. `None` means the model
    /// has nothing to say for the item: it is unknown, in the history, or not suggested at all.
    ///
    /// ```
    /// use recommend::{Fit, Interactions, ItemKNN, Recommend};
    ///
    /// let plays = Interactions::implicit([("ana", "dune"), ("ana", "alien"), ("ben", "heat")]);
    /// let model = ItemKNN::new().fit(&plays)?;
    ///
    /// let results = ["heat", "alien", "arrival"];
    /// let scores = model.score(&["dune"], &results);
    /// assert!(scores[0].is_none() && scores[1].is_some() && scores[2].is_none());
    ///
    /// // Best first, with the items the model has nothing to say for last, in their own order.
    /// let mut ordered: Vec<_> = results.iter().zip(scores).collect();
    /// ordered.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap());
    /// assert_eq!(*ordered[0].0, "alien");
    /// # Ok::<(), recommend::RecommendError>(())
    /// ```
    ///
    /// The models in this crate look the items up directly. The default goes through all of `rank`.
    fn score(&self, history: &[I], items: &[I]) -> Vec<Option<f64>>
    where
        I: Eq + Hash,
    {
        let ranked: HashMap<&I, f64> = self.rank(history).map(|r| (r.item, r.score)).collect();
        items.iter().map(|item| ranked.get(item).copied()).collect()
    }

    /// [`rank`](Recommend::rank) for a history of borrowed items, such as `&str` for a model of
    /// `String`s, which saves writing the conversion.
    ///
    /// ```
    /// use recommend::{Fit, Interactions, Popularity, Recommend};
    ///
    /// let plays = Interactions::implicit([("ana".to_string(), "dune".to_string())]);
    /// let model = Popularity::new().fit(&plays)?;
    ///
    /// let history: Vec<&str> = vec!["alien"];
    /// assert_eq!(model.rank_borrowed(&history).next().unwrap().item, "dune");
    /// # Ok::<(), recommend::RecommendError>(())
    /// ```
    ///
    /// Each item is copied with `to_owned` first, which is quick next to ranking. It isn't available
    /// on a `dyn Recommend`.
    fn rank_borrowed<'a, Q>(&'a self, history: &[&Q]) -> Ranking<'a, I>
    where
        Self: Sized,
        Q: ToOwned<Owned = I> + ?Sized,
    {
        let history: Vec<I> = history.iter().map(|&item| item.to_owned()).collect();
        self.rank(&history)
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

/// Predicts the ratings someone would give, from the ones they have given.
///
/// The person needn't be in the data the model was fitted on, so new users and today's ratings work
/// without fitting again.
///
/// These models don't [`Recommend`]. What people choose to rate at all says more about what they
/// will choose next than the ratings do. To recommend, fit one of the other models on the items
/// people rated highly.
pub trait Predict<I> {
    /// The rating someone with these ratings would give each of `items`, in the same order.
    ///
    /// There is always a prediction, within the range of the ratings the model was fitted on. The
    /// less is known about the person or the item, the closer it is to the average.
    ///
    /// Ratings of items the model doesn't know are ignored, and so are ones that are NaN or
    /// infinite. If an item is there twice, the later rating counts.
    fn predict(&self, ratings: &[(I, f64)], items: &[I]) -> Vec<f64>;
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

/// Forwards to the model, so a reference, a `Box` or an `Arc` of one recommends too: a model chosen
/// at run time can have a fallback, and one model can be shared between threads.
macro_rules! forward {
    ($($pointer:ty),+) => {$(
        impl<I, M: Recommend<I> + ?Sized> Recommend<I> for $pointer {
            fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
                (**self).rank(history)
            }

            fn score(&self, history: &[I], items: &[I]) -> Vec<Option<f64>>
            where
                I: Eq + Hash,
            {
                (**self).score(history, items)
            }
        }

        impl<I, M: Predict<I> + ?Sized> Predict<I> for $pointer {
            fn predict(&self, ratings: &[(I, f64)], items: &[I]) -> Vec<f64> {
                (**self).predict(ratings, items)
            }
        }
    )+};
}

forward!(&M, Box<M>, std::sync::Arc<M>);
