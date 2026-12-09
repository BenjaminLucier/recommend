/// A count as a number to calculate with.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts of users, items and ranks are far below 2^52, where f64 stops being exact"
)]
pub(crate) fn as_f64(count: usize) -> f64 {
    count as f64
}
