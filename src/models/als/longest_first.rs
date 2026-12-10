//! Ranking items by the product of their factors with a user's, working out as few as it can.

use std::collections::BinaryHeap;
use std::iter;

use crate::scored::{Scored, named};
use crate::{Ranking, Recommendation};

/// How much the products, rounded to `f32`, can exceed the lengths' product. Far more than they can.
const ROUNDING: f64 = 1.0 + 1e-3;

/// How many items are scored at a time, to begin with. It doubles each time, up to the largest.
const FIRST_BLOCK: usize = 256;
const LARGEST_BLOCK: usize = 65_536;

/// The items in order of the length of their factors, longest first.
///
/// No item can score more than its length times the user's, so once the best scores so far beat
/// that for the next item in this order, they beat every item not yet scored. A short ranking
/// then only scores the longest items.
#[derive(Debug, Clone)]
pub(super) struct LongestFirst {
    order: Vec<usize>,
    /// The lengths, in that order.
    lengths: Vec<f64>,
}

impl LongestFirst {
    /// From the rows of factors, `width` to a row.
    pub(super) fn new(rows: &[f32], width: usize) -> Self {
        let length = |row: &[f32]| {
            row.iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let lengths: Vec<f64> = rows.chunks_exact(width).map(length).collect();
        let mut order: Vec<usize> = (0..lengths.len()).collect();
        order.sort_unstable_by(|&a, &b| lengths[b].total_cmp(&lengths[a]).then(a.cmp(&b)));
        let lengths = order.iter().map(|&item| lengths[item]).collect();
        Self { order, lengths }
    }

    /// Every item with a product above 0, best first, ties to the lowest number, leaving out the
    /// items in `known`. It gives the same as scoring every item and sorting them.
    pub(super) fn rank<'a, I>(
        &'a self,
        rows: &'a [f32],
        user: Vec<f32>,
        mut known: Vec<usize>,
        items: &'a [I],
    ) -> Ranking<'a, I> {
        known.sort_unstable();
        let width = user.len();
        let user_length = user
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        let mut heap: BinaryHeap<Scored> = BinaryHeap::new();
        let mut next = 0;
        let mut block = FIRST_BLOCK;
        Box::new(iter::from_fn(move || -> Option<Recommendation<'a, I>> {
            loop {
                // The most any item not yet scored could score.
                let bound = match self.lengths.get(next) {
                    Some(length) => user_length * length * ROUNDING,
                    None => f64::NEG_INFINITY,
                };
                if bound <= 0.0 {
                    // None of the rest can score above 0.
                    next = self.order.len();
                }
                if let Some(best) = heap.peek().copied()
                    && (best.score > bound || next == self.order.len())
                {
                    heap.pop();
                    return Some(named(best, items));
                }
                if next == self.order.len() {
                    return None;
                }
                let end = (next + block).min(self.order.len());
                let scored = self.order[next..end].iter().map(|&item| Scored {
                    item,
                    score: f64::from(dot(&rows[item * width..][..width], &user)),
                });
                let wanted = |s: &Scored| s.score > 0.0 && known.binary_search(&s.item).is_err();
                // Gathered first, so the heap is built in one go rather than item by item.
                heap.extend(scored.filter(wanted).collect::<Vec<_>>());
                next = end;
                block = (block * 2).min(LARGEST_BLOCK);
            }
        }))
    }
}

/// The product of two rows of factors. Every score is worked out this way, so they agree exactly.
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a_lanes, a_rest) = a.as_chunks::<8>();
    let (b_lanes, b_rest) = b.as_chunks::<8>();
    let mut lanes = [0.0_f32; 8];
    for (a, b) in a_lanes.iter().zip(b_lanes) {
        for ((sum, a), b) in lanes.iter_mut().zip(a).zip(b) {
            *sum += a * b;
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    lanes.iter().sum::<f32>() + rest
}
