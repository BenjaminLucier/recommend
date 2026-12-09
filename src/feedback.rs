use std::fmt::Debug;

/// What [`Interactions`](crate::Interactions) record: [`Implicit`] or [`Explicit`] feedback.
///
/// It is part of the data's type, so a model that learns from ratings can't be fitted on clicks.
/// The trait is sealed: these are the only two.
pub trait Feedback: sealed::Sealed {
    /// What is stored with each interaction.
    type Value: Copy + Debug + PartialEq;
}

/// What people did: clicks, plays, purchases.
///
/// An item someone never touched says little. They may dislike it, or not know it exists. Each
/// interaction has a weight: how many times it happened, or how much, such as minutes listened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Implicit;

/// What people said: ratings.
///
/// An item someone didn't rate is unknown, never a rating of 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Explicit;

impl Feedback for Implicit {
    /// The weight.
    type Value = f64;
}

impl Feedback for Explicit {
    /// The rating.
    type Value = f64;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Implicit {}
    impl Sealed for super::Explicit {}
}
