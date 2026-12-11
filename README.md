# recommend

Recommender systems for Rust.

[User guide](https://benjaminlucier.github.io/recommend/) ·
[How it behaves](https://github.com/BenjaminLucier/recommend/tree/main/spec) ·
[Changelog](CHANGELOG.md)

> **Status:** early development, `0.0.x`. Every release may break the API.

**Polars to production.** recommend picks up where a dataframe library such as Polars hands off, at
plain rows of users and items, and aims to cover everything from there to recommendations running
in production, in Rust. It is the sibling of
[predict](https://benjaminlucier.github.io/predict/), which does the same for machine learning on
feature data.

## What's here

- **`Interactions`**, the data models learn from. It takes your own id types, and keeps what people
  did (clicks, plays, purchases) apart from what they said (ratings).
- **`ItemKNN`**: people who chose this also chose that.
- **`RP3beta`**: like `ItemKNN`, with a setting for how much popular items are held back. Tuned,
  it can beat `ALS` where people mostly go back to popular things, as on Gowalla.
- **`EASE`**: learns how all items relate at once. More accurate than `ItemKNN` on MovieLens, for
  catalogues of up to tens of thousands of items.
- **`NextItem`**: what people choose next, from what they chose just before. Where order matters,
  it is far more accurate than the others.
- **`ALS`**: matrix factorisation, for catalogues too big for `EASE`. It is the one that uses
  weights, such as play counts, from `Interactions::weighted` or repeated pairs.
  `with_new_items` adds items nobody has chosen yet, from tags such as genres, without fitting
  again.
- **`Popularity`**: the baseline to beat, and a fallback for people with no history.
- **`evaluate`**: recall, hit rate and NDCG on what people went on to choose, and how many
  different items were recommended, how popular and novel they were, and how concentrated.
  `evaluate_new_items` does the same for new items, and `evaluate_next` checks the very next item.
  `split_last` holds out each user's last items to test on, and the crate docs show how to tune a
  model's settings with it.

For ratings:

- **`BiasedMF`** predicts what someone would rate an item: matrix factorisation with biases.
- **`Bias`**: the baseline to beat, from how good an item is and how generous a person is.
- **`evaluate_ratings`**: RMSE and MAE.

For production:

- **`rank`** is an iterator over everything a model suggests, best first. Leave out what's sold out
  with a plain `filter`: `model.rank(&history).filter(|r| in_stock.contains(r.item)).take(10)`.
- **`score`** gives a model's scores for items from elsewhere, such as search results, to put
  them in order.
- **`with_fallback`** carries on with another model when the first has no more, so newcomers get
  something too.
- **The `serde` feature** saves fitted models, their settings and evaluation reports, and loads
  them again. A saved model keeps loading in later versions.

Models work from a history of items or ratings, not a user id. New users and today's activity work
without fitting again.

## Example

```rust
use recommend::{Fit, Interactions, ItemKNN, Recommend, evaluate};

/// `(user, item)` pairs, oldest first.
fn try_it(events: &[(u64, &'static str)]) -> recommend::Result<()> {
    let (past, recent) = events.split_at(events.len() * 9 / 10);
    let train = Interactions::implicit(past.iter().copied());
    let test = Interactions::implicit(recent.iter().copied());

    let model = ItemKNN::new().fit(&train)?;
    println!("{}", evaluate(&model, &train, &test, 10)?);

    for recommendation in model.recommend(&["dune", "alien"], 10) {
        println!("{} {:.3}", recommendation.item, recommendation.score);
    }
    Ok(())
}
```

## Roadmap

- **Hybrid:** recommending to new people from what you know about them

The aim is one or two of the best models for each, not every algorithm.

## Minimum Rust version

Rust 1.88.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this project by you, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any additional
terms or conditions.
