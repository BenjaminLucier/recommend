use crate::Recommendation;

/// An item, by number, and its score.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Scored {
    pub(crate) item: usize,
    pub(crate) score: f64,
}

/// Cuts `scored` down to the `k` best, best first. Ties go to the lower item number.
pub(crate) fn keep_best(scored: &mut Vec<Scored>, k: usize) {
    let best_first = |a: &Scored, b: &Scored| b.score.total_cmp(&a.score).then(a.item.cmp(&b.item));
    // Set the best k apart first, so only those are sorted.
    if k < scored.len() {
        scored.select_nth_unstable_by(k, best_first);
        scored.truncate(k);
    }
    scored.sort_unstable_by(best_first);
}

/// Numbers back to the caller's ids: `items` holds them in number order.
pub(crate) fn named<'a, I>(scored: &[Scored], items: &'a [I]) -> Vec<Recommendation<'a, I>> {
    scored
        .iter()
        .map(|&Scored { item, score }| Recommendation {
            item: &items[item],
            score,
        })
        .collect()
}
