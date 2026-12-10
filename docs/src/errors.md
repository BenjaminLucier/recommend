# Errors

Every fallible function returns `Result<T, RecommendError>`, and `recommend::Result<T>`
is shorthand for it. Nothing panics on bad input. `RecommendError` is
`#[non_exhaustive]`, so match it with a `_` arm.

| Error | When |
|---|---|
| `EmptyInput` | fitting on interactions with no rows |
| `InvalidParameter { name, reason }` | a setting out of range when fitting, such as an `l2` of 0, or `k` of 0 when evaluating. `name` is the setting as in its `with_` method |
| `TooManyItems { n_items, max_items }` | `EASE` or `NextItem` on more items than `max_items`, as their memory grows with the square |
| `NothingToEvaluate` | every person in the test data was skipped |
| `InvalidWeight { row, value }` | a weight that is NaN, infinite, or not above 0 |
| `NonFiniteRating { row, value }` | a rating that is NaN or infinite |
| `DuplicateRating { row, first_row }` | a person rated the same item twice |

Rows are positions in the input, counted from 0, so an error points at the row
to fix.

Recommending and predicting never fail. Unknown items are ignored, and a model
with nothing to suggest gives a short or empty list.

Loading a saved model that doesn't fit together is a serde error from your
format's library, with a message saying what is wrong. See
[Saving](saving.md#checked-on-loading).
