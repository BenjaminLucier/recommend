use std::hash::Hash;

use rayon::prelude::*;

use crate::ids::Ids;

/// How strongly each tag's numbers are pulled towards 0: as if 10 more items had the tag and
/// nothing to say. Found on `MovieLens` 1M, where 10 to 100 do about as well.
const L2: f64 = 10.0;

/// Guesses a new item's factors from its tags, by ridge regression on items whose factors are
/// known. A guess is the sum of its tags' numbers, plus some that every item shares.
///
/// `known` has the tags of each item, by number and without repeats. `factors` has a row of `width`
/// for each of them, and so does the result for each of `new`.
pub(crate) fn guess_factors(
    known: &[Vec<usize>],
    factors: &[f64],
    width: usize,
    n_tags: usize,
    new: &[Vec<usize>],
) -> Vec<f64> {
    let columns: Vec<Vec<f64>> = (0..width)
        .into_par_iter()
        .map(|factor| {
            let target: Vec<f64> = factors[factor..].iter().step_by(width).copied().collect();
            let weights = ridge(known, &target, n_tags);
            new.iter().map(|tags| sum(&weights, tags)).collect()
        })
        .collect();
    let rows = (0..new.len()).flat_map(|row| columns.iter().map(move |column| column[row]));
    rows.collect()
}

/// The number for each tag, and last the one every item shares, that bring the items' sums closest
/// to `target`.
///
/// It uses conjugate gradients, which only needs the tags each item has. A table of every tag
/// against every other would be too big for something like authors' names.
fn ridge(items: &[Vec<usize>], target: &[f64], n_tags: usize) -> Vec<f64> {
    // Dividing by how often each tag is used gets there in far fewer steps.
    let mut scale = vec![L2; n_tags + 1];
    for tags in items {
        add(&mut scale, tags, 1.0);
    }
    let mut weights = vec![0.0; n_tags + 1];
    let mut residual = vec![0.0; n_tags + 1];
    for (tags, &value) in items.iter().zip(target) {
        add(&mut residual, tags, value);
    }
    let mut direction: Vec<f64> = residual.iter().zip(&scale).map(|(r, s)| r / s).collect();
    let mut size = dot(&residual, &direction);
    let close_enough = size * 1e-20;

    for _ in 0..1000 {
        if size <= close_enough {
            break;
        }
        let mut change: Vec<f64> = direction.iter().map(|d| L2 * d).collect();
        for tags in items {
            add(&mut change, tags, sum(&direction, tags));
        }
        let step = size / dot(&direction, &change);
        for i in 0..weights.len() {
            weights[i] += step * direction[i];
            residual[i] -= step * change[i];
        }
        let scaled: Vec<f64> = residual.iter().zip(&scale).map(|(r, s)| r / s).collect();
        let next = dot(&residual, &scaled);
        for (d, s) in direction.iter_mut().zip(scaled) {
            *d = s + next / size * *d;
        }
        size = next;
    }
    weights
}

/// An item's sum: its tags' numbers and the shared one.
fn sum(weights: &[f64], tags: &[usize]) -> f64 {
    let own: f64 = tags.iter().map(|&tag| weights[tag]).sum();
    own + weights[weights.len() - 1]
}

/// Adds `value` for each of an item's tags and for the shared number.
fn add(totals: &mut [f64], tags: &[usize], value: f64) {
    for &tag in tags {
        totals[tag] += value;
    }
    let shared = totals.len() - 1;
    totals[shared] += value;
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Every item's tags by number, in the order items first appear. An item given twice gets both
/// lots, and repeats count once.
pub(crate) fn gather<I, T, S>(tagged: impl IntoIterator<Item = (I, S)>) -> (Ids<I>, Vec<Vec<T>>)
where
    I: Clone + Eq + Hash,
    S: IntoIterator<Item = T>,
{
    let mut items = Ids::new();
    let mut tags: Vec<Vec<T>> = Vec::new();
    for (item, own) in tagged {
        let number = items.number(item);
        if number == tags.len() {
            tags.push(Vec::new());
        }
        tags[number].extend(own);
    }
    (items, tags)
}
