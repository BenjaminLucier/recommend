# Getting started

Add the crate, with the `serde` feature if you will save models:

```sh
cargo add recommend
cargo add recommend --features serde
```

It needs Rust 1.88 or newer.

## From rows to recommendations

The data is a list of who interacted with what, oldest first. Ids can be any
type that can be hashed and compared: strings here, numbers in most apps.
Split it at a moment in time, so that the model learns from the past and is
tested on what came after:

```rust,ignore
{{#rustdoc_include ../../examples/getting_started.rs:data}}
```

`Interactions::implicit` is for things people did, such as watching a film.
Ratings, things people said, have their own constructor, and the type keeps
the two apart. See [Interactions](interactions.md).

Fit a model and ask it for recommendations. A model recommends from a
*history*, the items someone has chosen, so you pass the history itself rather
than a user id:

```rust,ignore
{{#rustdoc_include ../../examples/getting_started.rs:recommend}}
```

This prints `ronin 0.707`. Cleo and Dan both watched Heat, and Cleo also watched
Ronin, so `ItemKNN`, which recommends items that share people, puts Ronin
first. Its score, 0.707, is the cosine similarity of the two films:
$1/\sqrt{2 \cdot 1}$, one shared viewer out of two and one.

## Does it beat the baseline?

A model is only worth having if it does better than recommending whatever is
popular. `evaluate` gives each person in the test data the model's top `k`
items for their history, and checks them against what they went on to watch:

```rust,ignore
{{#rustdoc_include ../../examples/getting_started.rs:evaluate}}
```

```text
ItemKNN:    recall@1 1.000, hit rate@1 1.000, NDCG@1 1.000, 2 items recommended, ...
Popularity: recall@1 0.500, hit rate@1 0.500, NDCG@1 0.500, 2 items recommended, ...
```

`ItemKNN` finds both films people watched next; `Popularity` finds one of
them. On real data the numbers are far lower: on MovieLens 1M, the best model
here finds 9% of the films people went on to rate highly in its top 10, against
4% for popularity. [Evaluating](evaluating.md)
explains each number in the report.

## Where next

- Which model to use: [Choosing a model](choosing.md).
- Filtering, paging and scoring items from elsewhere: [Recommending](recommending.md).
- Choosing a model's settings without fooling yourself: [Tuning](tuning.md).
- Running it in a service: [In production](production.md).
