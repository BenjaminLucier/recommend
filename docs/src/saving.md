# Saving

With the `serde` feature, every fitted model can be saved and loaded again, in
any format [serde](https://serde.rs) supports, so a restart doesn't mean fitting
again. So can every model's settings and the evaluation reports. The crate does
no file handling itself.

```toml
recommend = { version = "0.0", features = ["serde"] }
```

## Models

```rust,ignore
{{#rustdoc_include ../../examples/saving.rs:model}}
```

A loaded model gives the same results as the one that was saved. Use a binary
format for big models: a fitted [`EASE`](ease.md) for 18,000 items is 1.3 GB in
one, and more than three times that in JSON.

## Old saves keep loading

Every saved model records the number of its format:

```json
{"format":1,"neighbors":{"items":["alien","dune"], ...}}
```

Later versions of the crate keep loading every format from 1 on, and give the
same results. A change that old saves couldn't load gets a new number, and the
crate goes on reading the old ones. The repository keeps a model of every kind
saved in each format, and its tests check that they still load, recommend what
they did, and save to the same text.

A model in a format this version doesn't know, such as one saved by a newer
version, is refused with a message saying which. Models saved by 0.0.12 or
earlier have no number and have to be fitted again.

## Checked on loading

A saved model whose parts don't fit together, such as from a corrupted file or
one edited by hand, is refused when it loads, not when it is first asked for
recommendations:

```rust,ignore
{{#rustdoc_include ../../examples/saving.rs:broken}}
```

## Settings

Settings are saved under the names of their `with_` methods, so they can live in
a config file. A missing one takes its default, and an unknown one is refused,
so a typo isn't silently ignored:

```rust,ignore
{{#rustdoc_include ../../examples/saving.rs:settings}}
```

Settings are checked when fitting, not when loading, as when they are set in
code.

## Reports

`RankingReport` and `RatingReport` save too, to keep a record of each model's
scores next to the settings that got them.
