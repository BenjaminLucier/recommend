use std::collections::HashSet;
use std::hash::Hash;
use std::iter;

use crate::format::Format;
use crate::{Ranking, Recommend};

/// A model that another takes over from when it has no more to suggest, from
/// [`with_fallback`](Recommend::with_fallback).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WithFallback<M, F> {
    /// The version of the saved format.
    #[cfg_attr(
        not(feature = "serde"),
        expect(dead_code, reason = "only saving and loading read it")
    )]
    format: Format,
    model: M,
    fallback: F,
}

impl<M, F> WithFallback<M, F> {
    pub(crate) fn new(model: M, fallback: F) -> Self {
        Self {
            format: Format,
            model,
            fallback,
        }
    }
}

impl<I, M, F> Recommend<I> for WithFallback<M, F>
where
    I: Eq + Hash,
    M: Recommend<I>,
    F: Recommend<I>,
{
    fn rank<'a>(&'a self, history: &[I]) -> Ranking<'a, I> {
        let mut first = self.model.rank(history).fuse();
        let mut second = self.fallback.rank(history);
        let mut listed = HashSet::new();
        // The last score from the model, and the first from the fallback.
        let mut worst = None;
        let mut best = None;
        Box::new(iter::from_fn(move || {
            if let Some(recommendation) = first.next() {
                listed.insert(recommendation.item);
                worst = Some(recommendation.score);
                return Some(recommendation);
            }
            let mut recommendation = second.find(|r| !listed.contains(r.item))?;
            // The two models' scores mean different things. Lower the second's, all by the same
            // amount, so that its best is level with the first's worst.
            if let Some(worst) = worst {
                let best = *best.get_or_insert(recommendation.score);
                recommendation.score = worst + (recommendation.score - best);
            }
            Some(recommendation)
        }))
    }
}
