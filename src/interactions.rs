use std::borrow::Borrow;
use std::hash::Hash;
use std::ops::Range;

use crate::ids::Ids;
use crate::{Explicit, Feedback, Implicit, RecommendError, Result};

/// Who interacted with what: the data every model learns from.
///
/// `U` and `I` are your own user and item ids, of any type that can be a `HashMap` key. `F` is the
/// kind of feedback, set by the constructor: [`implicit`](Interactions::implicit) for what people
/// did, [`explicit`](Interactions::explicit) for ratings.
///
/// Give the rows oldest first. Each user's items keep that order.
///
/// ```
/// use recommend::Interactions;
///
/// let plays = Interactions::implicit([("ana", "dune"), ("ana", "alien"), ("ben", "dune")]);
///
/// assert_eq!((plays.n_users(), plays.n_items()), (2, 2));
/// assert!(plays.history("ana").unwrap().eq(&["dune", "alien"]));
/// assert!(plays.history("cleo").is_none());
/// ```
#[derive(Debug, Clone)]
pub struct Interactions<U, I, F: Feedback = Implicit> {
    users: Ids<U>,
    items: Ids<I>,
    /// User `u`'s interactions are positions `offsets[u]..offsets[u + 1]` of the next two.
    offsets: Vec<usize>,
    /// Item numbers.
    item_numbers: Vec<usize>,
    values: Vec<F::Value>,
}

impl<U, I> Interactions<U, I, Implicit>
where
    U: Clone + Eq + Hash,
    I: Clone + Eq + Hash,
{
    /// Interactions from `(user, item)` pairs, such as clicks, plays or purchases.
    ///
    /// A repeated pair is one interaction, where it first appears, with a weight of how many times
    /// it appears.
    pub fn implicit(pairs: impl IntoIterator<Item = (U, I)>) -> Self {
        let rows = pairs.into_iter().map(|(user, item)| (user, item, 1.0));
        Self::group(rows, |weight, more| *weight += more).0
    }

    /// Interactions from `(user, item, weight)` triples, where the weight says how much: a number
    /// of plays or purchases, or minutes listened.
    ///
    /// A repeated pair is one interaction, where it first appears, with the weights added up.
    ///
    /// ```
    /// use recommend::Interactions;
    ///
    /// let plays = Interactions::weighted([("ana", "dune", 3.0), ("ana", "heat", 1.0)])?;
    ///
    /// assert!(plays.weights("ana").unwrap().eq([(&"dune", 3.0), (&"heat", 1.0)]));
    /// # Ok::<(), recommend::RecommendError>(())
    /// ```
    ///
    /// Only [`ALS`](crate::ALS) uses weights. The other models only see whether there was an
    /// interaction.
    ///
    /// # Errors
    ///
    /// `InvalidWeight` at the first weight that is NaN, infinite, or not above 0.
    pub fn weighted(rows: impl IntoIterator<Item = (U, I, f64)>) -> Result<Self> {
        let mut invalid = None;
        let rows = rows
            .into_iter()
            .enumerate()
            .map(|(row, (user, item, value))| {
                if !(value.is_finite() && value > 0.0) && invalid.is_none() {
                    invalid = Some(RecommendError::InvalidWeight { row, value });
                }
                (user, item, value)
            });
        let interactions = Self::group(rows, |weight, more| *weight += more).0;
        invalid.map_or(Ok(interactions), Err)
    }

    /// The items a user interacted with and their weights, oldest first, or `None` for an unknown
    /// user.
    pub fn weights<Q>(&self, user: &Q) -> Option<impl Iterator<Item = (&I, f64)>>
    where
        U: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let range = self.range(self.users.find(user)?);
        let weights = self.values[range.clone()].iter().copied();
        Some(self.items_at(range).zip(weights))
    }

    /// The items a user interacted with, oldest first, or `None` for an unknown user.
    pub fn history<Q>(&self, user: &Q) -> Option<impl Iterator<Item = &I>>
    where
        U: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let range = self.range(self.users.find(user)?);
        Some(self.items_at(range))
    }
}

impl<U, I> Interactions<U, I, Explicit>
where
    U: Clone + Eq + Hash,
    I: Clone + Eq + Hash,
{
    /// Interactions from `(user, item, rating)` triples. Any scale works.
    ///
    /// ```
    /// use recommend::Interactions;
    ///
    /// let ratings = Interactions::explicit([("ana", "dune", 5.0), ("ana", "alien", 3.5)])?;
    ///
    /// assert!(ratings.ratings("ana").unwrap().eq([(&"dune", 5.0), (&"alien", 3.5)]));
    /// # Ok::<(), recommend::RecommendError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Checked in this order, each at the first bad row:
    ///
    /// - `NonFiniteRating` if a rating is NaN or infinite.
    /// - `DuplicateRating` if a user rates an item twice. Which one counts is your call: keep the
    ///   latest, or their mean.
    pub fn explicit(ratings: impl IntoIterator<Item = (U, I, f64)>) -> Result<Self> {
        let mut non_finite = None;
        let rows = ratings.into_iter().enumerate().map(|(row, rating)| {
            if !rating.2.is_finite() && non_finite.is_none() {
                non_finite = Some(RecommendError::NonFiniteRating {
                    row,
                    value: rating.2,
                });
            }
            rating
        });
        let (interactions, repeat) = Self::group(rows, |_, _| {});
        if let Some(error) = non_finite {
            return Err(error);
        }
        match repeat {
            Some(Repeat { row, first_row }) => {
                Err(RecommendError::DuplicateRating { row, first_row })
            }
            None => Ok(interactions),
        }
    }

    /// The items a user rated and their ratings, oldest first, or `None` for an unknown user.
    pub fn ratings<Q>(&self, user: &Q) -> Option<impl Iterator<Item = (&I, f64)>>
    where
        U: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let range = self.range(self.users.find(user)?);
        let ratings = self.values[range.clone()].iter().copied();
        Some(self.items_at(range).zip(ratings))
    }
}

impl<U, I> Interactions<U, I, Explicit> {
    /// Each user's ratings with the items' numbers, in user order.
    pub(crate) fn ratings_by_user(&self) -> Vec<Vec<(usize, f64)>> {
        let ratings = |user| {
            let range = self.range(user);
            let items = self.item_numbers[range.clone()].iter().copied();
            items.zip(self.values[range].iter().copied()).collect()
        };
        (0..self.n_users()).map(ratings).collect()
    }

    /// Each item's ratings with the users' numbers, in item order.
    pub(crate) fn ratings_by_item(&self) -> Vec<Vec<(usize, f64)>> {
        let mut by_item = vec![Vec::new(); self.n_items()];
        for (user, ratings) in self.ratings_by_user().into_iter().enumerate() {
            for (item, rating) in ratings {
                by_item[item].push((user, rating));
            }
        }
        by_item
    }

    /// Every rating.
    pub(crate) fn values(&self) -> &[f64] {
        &self.values
    }
}

impl<U, I, F: Feedback> Interactions<U, I, F> {
    /// How many users there are.
    pub fn n_users(&self) -> usize {
        self.users().len()
    }

    /// How many different items there are.
    pub fn n_items(&self) -> usize {
        self.items().len()
    }

    /// How many interactions there are, with repeats counted once.
    pub fn n_interactions(&self) -> usize {
        self.item_numbers.len()
    }

    /// Every user, in the order they first appear.
    pub fn users(&self) -> &[U] {
        self.users.as_slice()
    }

    /// Every item, in the order they first appear.
    pub fn items(&self) -> &[I] {
        self.items.as_slice()
    }

    /// The items' numbering.
    pub(crate) fn item_ids(&self) -> &Ids<I> {
        &self.items
    }

    /// Each user's items, as numbers, in user order.
    pub(crate) fn item_numbers_by_user(&self) -> impl Iterator<Item = &[usize]> {
        (0..self.n_users()).map(|user| &self.item_numbers[self.range(user)])
    }

    /// Each item's users, as numbers, in item order.
    pub(crate) fn users_by_item(&self) -> Vec<Vec<usize>> {
        let mut users = vec![Vec::new(); self.n_items()];
        for (user, history) in self.item_numbers_by_user().enumerate() {
            for &item in history {
                users[item].push(user);
            }
        }
        users
    }

    /// Each user's values, in user order and in the same order as their items.
    pub(crate) fn values_by_user(&self) -> impl Iterator<Item = &[F::Value]> {
        (0..self.n_users()).map(|user| &self.values[self.range(user)])
    }

    /// Each item's values, in item order and in the same order as [`Self::users_by_item`].
    pub(crate) fn values_by_item(&self) -> Vec<Vec<F::Value>> {
        let mut values = vec![Vec::new(); self.n_items()];
        for (items, own) in self.item_numbers_by_user().zip(self.values_by_user()) {
            for (&item, &value) in items.iter().zip(own) {
                values[item].push(value);
            }
        }
        values
    }

    /// Every interaction's item, as a number: a position in `items()`.
    pub(crate) fn item_numbers(&self) -> &[usize] {
        &self.item_numbers
    }

    /// Where a user's interactions are, by the user's number.
    fn range(&self, user: usize) -> Range<usize> {
        self.offsets[user]..self.offsets[user + 1]
    }

    fn items_at(&self, range: Range<usize>) -> impl Iterator<Item = &I> {
        self.item_numbers[range]
            .iter()
            .map(|&item| &self.items()[item])
    }
}

impl<U, I, F> Interactions<U, I, F>
where
    U: Clone + Eq + Hash,
    I: Clone + Eq + Hash,
    F: Feedback,
{
    /// Splits off each user's last `n` items, to test a model fitted on the rest.
    ///
    /// Returns the older items, then the last ones. Everyone keeps at least their first item in
    /// the first part, so everyone tested has a history. Users and items keep their order.
    ///
    /// ```
    /// use recommend::Interactions;
    ///
    /// let plays = Interactions::implicit([
    ///     ("ana", "alien"),
    ///     ("ana", "aliens"),
    ///     ("ana", "alien 3"),
    ///     ("ben", "alien"),
    ///     ("ben", "aliens"),
    ///     ("ben", "alien 3"),
    ///     ("cleo", "heat"),
    /// ]);
    /// let (train, test) = plays.split_last(1);
    /// assert!(train.history("ana").unwrap().eq(&["alien", "aliens"]));
    /// assert!(test.history("ana").unwrap().eq(&["alien 3"]));
    /// assert!(test.history("cleo").is_none());
    /// ```
    ///
    /// The model still learns from a time when others had already chosen what a user is tested on.
    /// To cut everyone off at the same moment, split the rows before building the interactions, as
    /// in the [crate example](crate).
    pub fn split_last(&self, n: usize) -> (Self, Self) {
        let n_older = |range: &Range<usize>| range.len() - n.min(range.len().saturating_sub(1));
        let older = self.part(|range| range.start..range.start + n_older(&range));
        let last = self.part(|range| range.start + n_older(&range)..range.end);
        (older, last)
    }

    /// The interactions in the range `keep` picks out of each user's, with the users and items that
    /// still have some, in the same order.
    fn part(&self, keep: impl Fn(Range<usize>) -> Range<usize>) -> Self {
        let kept: Vec<(usize, Range<usize>)> = (0..self.n_users())
            .map(|user| (user, keep(self.range(user))))
            .filter(|(_, range)| !range.is_empty())
            .collect();
        let mut used = vec![false; self.n_items()];
        for (_, range) in &kept {
            for &item in &self.item_numbers[range.clone()] {
                used[item] = true;
            }
        }
        let mut items = Ids::new();
        let mut renumbered = vec![0; self.n_items()];
        for (number, item) in self.items().iter().enumerate() {
            if used[number] {
                renumbered[number] = items.number(item.clone());
            }
        }

        let mut users = Ids::new();
        let mut offsets = vec![0];
        let mut item_numbers = Vec::new();
        let mut values = Vec::new();
        for (user, range) in kept {
            users.number(self.users()[user].clone());
            let numbers = self.item_numbers[range.clone()].iter();
            item_numbers.extend(numbers.map(|&item| renumbered[item]));
            values.extend_from_slice(&self.values[range]);
            offsets.push(item_numbers.len());
        }
        Self {
            users,
            items,
            offsets,
            item_numbers,
            values,
        }
    }
}

/// A row with the same user and item as an earlier one.
struct Repeat {
    row: usize,
    first_row: usize,
}

impl<U, I, F> Interactions<U, I, F>
where
    U: Clone + Eq + Hash,
    I: Clone + Eq + Hash,
    F: Feedback,
{
    /// Numbers the ids and gathers each user's rows, keeping their order. A repeat is kept where it
    /// first appears, and `combine` adds the repeat's value to it. Also returns the earliest repeat.
    fn group(
        rows: impl IntoIterator<Item = (U, I, F::Value)>,
        combine: impl Fn(&mut F::Value, F::Value),
    ) -> (Self, Option<Repeat>) {
        let mut users = Ids::new();
        let mut items = Ids::new();
        let rows: Vec<(usize, usize, F::Value)> = rows
            .into_iter()
            .map(|(user, item, value)| (users.number(user), items.number(item), value))
            .collect();

        // The sort is stable, so each user's rows stay in input order.
        let mut by_user: Vec<usize> = (0..rows.len()).collect();
        by_user.sort_by_key(|&row| rows[row].0);

        let mut offsets = vec![0];
        let mut item_numbers = Vec::with_capacity(rows.len());
        let mut values = Vec::with_capacity(rows.len());
        let mut earliest_repeat: Option<Repeat> = None;
        // For each item, the last row kept for it and where its value is. It is a repeat if that
        // row is the same user's.
        let mut last_kept: Vec<Option<(usize, usize)>> = vec![None; items.as_slice().len()];

        for user_rows in by_user.chunk_by(|&a, &b| rows[a].0 == rows[b].0) {
            for &row in user_rows {
                let (user, item, value) = rows[row];
                match last_kept[item] {
                    Some((first_row, position)) if rows[first_row].0 == user => {
                        combine(&mut values[position], value);
                        if earliest_repeat.as_ref().is_none_or(|r| row < r.row) {
                            earliest_repeat = Some(Repeat { row, first_row });
                        }
                    }
                    _ => {
                        last_kept[item] = Some((row, values.len()));
                        item_numbers.push(item);
                        values.push(value);
                    }
                }
            }
            offsets.push(item_numbers.len());
        }

        let interactions = Self {
            users,
            items,
            offsets,
            item_numbers,
            values,
        };
        (interactions, earliest_repeat)
    }
}
