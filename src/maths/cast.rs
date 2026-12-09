/// A count as a number to calculate with.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts of users, items and ranks are far below 2^52, where f64 stops being exact"
)]
pub(crate) fn as_f64(count: usize) -> f64 {
    count as f64
}

/// A number to store in a fitted model.
#[expect(
    clippy::cast_possible_truncation,
    reason = "f32 halves the model's size, and its 7 digits are plenty for ranking"
)]
pub(crate) fn narrow(value: f64) -> f32 {
    value as f32
}
