---
code: [src/ids.rs, src/popularity.rs, src/item_knn.rs, src/ease.rs, src/next_item.rs, src/als.rs, src/bias.rs, src/biased_mf.rs, src/fallback.rs]
tests: [tests/serde.rs]
---
# Saving

Store a fitted model and load it again, so a restart doesn't mean fitting again.

## How it works
With the `serde` feature on, every fitted model can be written in any format serde supports. The
crate does no file handling itself.

## Rules
- A loaded model gives the same results as the one that was saved.
- A saved model whose parts don't match is refused when loading, not when recommending.
- While the crate is `0.0.x`, a model is only meant to be loaded by the version that saved it.

## Not obvious
`EASE` is big: 1.3 GB for 18,000 items in a binary format. JSON takes more than three times that.
