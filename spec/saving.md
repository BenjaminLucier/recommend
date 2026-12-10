---
code: [src/format.rs, src/evaluate.rs, src/ids.rs, src/models/popularity.rs, src/models/item_knn.rs, src/models/rp3beta.rs, src/models/item_neighbors.rs, src/models/ease.rs, src/models/next_item.rs, src/models/item_weights.rs, src/models/als.rs, src/models/bias.rs, src/models/biased_mf.rs, src/fallback.rs]
tests: [tests/serde.rs, tests/old_saves.rs]
---
# Saving

Store a fitted model and load it again, so a restart doesn't mean fitting again.

## How it works
With the `serde` feature on, every fitted model can be written in any format serde supports, and
so can every model's settings and the evaluation reports. The crate does no file handling itself.

## Rules
- A loaded model gives the same results as the one that was saved.
- A saved model whose parts don't match is refused when loading, not when recommending.
- A saved model records the number of its format, as `format`. Later versions of the crate keep
  loading every format from 1 on, and give the same results.
- A change that old saves can't load gets a new format number; the tests keep a model saved in
  each format, which are never changed.
- A model from a format this version doesn't read is refused, saying which format it was. Models
  saved by 0.0.12 or earlier have no number and are refused: fit them again.
- Settings are saved under the names of their `with_` methods. A missing one takes its default, and
  an unknown one is refused, so a typo isn't silently ignored.
- Settings are checked when fitting, not when loading, as when they are set in code.

## Not obvious
`EASE` is big: 1.3 GB for 18,000 items in a binary format. JSON takes more than three times that.

The number is in every model, a fallback and the models inside it included, so any one of them can
be saved alone. It is one small field, so it costs nothing in a binary format.

Saving a loaded format-1 model gives the same text as the file it came from; the tests check this,
so a change to how a model is written can't go unnoticed.
