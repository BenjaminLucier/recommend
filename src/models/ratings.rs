use std::collections::HashMap;
use std::hash::Hash;

use crate::ids::Ids;
use crate::maths::cast::as_f64;

/// The ratings a model was fitted on: their mean, lowest and highest.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Scale {
    pub(crate) mean: f64,
    lowest: f64,
    highest: f64,
}

impl Scale {
    /// `ratings` must not be empty.
    pub(crate) fn new(ratings: &[f64]) -> Self {
        // Divided first, so that adding up huge ratings can't overflow.
        let n = as_f64(ratings.len());
        Self {
            mean: ratings.iter().map(|rating| rating / n).sum(),
            lowest: ratings.iter().copied().fold(f64::INFINITY, f64::min),
            highest: ratings.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }

    /// The nearest rating that isn't lower than the lowest or higher than the highest.
    pub(crate) fn clip(&self, rating: f64) -> f64 {
        rating.max(self.lowest).min(self.highest)
    }
}

/// Someone's ratings by item number, without unknown items and ratings that aren't finite. If an
/// item is there twice, the later rating counts.
pub(crate) fn usable<I: Clone + Eq + Hash>(
    items: &Ids<I>,
    ratings: &[(I, f64)],
) -> Vec<(usize, f64)> {
    let mut usable: Vec<(usize, f64)> = Vec::new();
    let mut positions = HashMap::new();
    for (item, rating) in ratings {
        if let Some(item) = items.find(item).filter(|_| rating.is_finite()) {
            let position = *positions.entry(item).or_insert(usable.len());
            if position == usable.len() {
                usable.push((item, *rating));
            } else {
                usable[position].1 = *rating;
            }
        }
    }
    usable
}
