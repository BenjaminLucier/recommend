---
code: [src/evaluate.rs, src/ids.rs, src/models/popularity.rs, src/models/item_knn.rs, src/models/rp3beta.rs, src/models/item_neighbors.rs, src/models/ease.rs, src/models/next_item.rs, src/models/item_weights.rs, src/models/als.rs, src/models/bias.rs, src/models/biased_mf.rs, src/fallback.rs]
tests: [tests/serde.rs]
---
# Saving

Store a fitted model and load it again, so a restart doesn't mean fitting again.

## How it works
With the `serde` feature on, every fitted model can be written in any format serde supports, and
so can every model's settings and the evaluation reports. The crate does no file handling itself.

## Rules
- A loaded model gives the same results as the one that was saved.
- A saved model whose parts don't match is refused when loading, not when recommending.
- While the crate is `0.0.x`, a model is only meant to be loaded by the version that saved it.
- Settings are saved under the names of their `with_` methods. A missing one takes its default, and
  an unknown one is refused, so a typo isn't silently ignored.
- Settings are checked when fitting, not when loading, as when they are set in code.

## Not obvious
`EASE` is big: 1.3 GB for 18,000 items in a binary format. JSON takes more than three times that.
