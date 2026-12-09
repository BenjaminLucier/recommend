//! The models, each a config that fits and the fitted model it returns, and what they share.

pub(crate) mod als;
pub(crate) mod bias;
pub(crate) mod biased_mf;
pub(crate) mod ease;
pub(crate) mod item_knn;
mod item_neighbors;
mod item_weights;
mod new_items;
pub(crate) mod next_item;
pub(crate) mod popularity;
mod ratings;
pub(crate) mod rp3beta;
