# recommend

Recommender systems for Rust.

[How it behaves](https://github.com/BenjaminLucier/recommend/tree/main/spec) ·
[Changelog](CHANGELOG.md)

> **Status:** early development, `0.0.x`. Every release may break the API.

**Polars to production.** recommend picks up where a dataframe library such as Polars hands off, at
plain rows of users and items, and aims to cover everything from there to recommendations running
in production, in Rust. It is the sibling of [predict](https://predict.rs), which does the same for
machine learning on feature data.

## What's here

`Interactions`, the data every model will learn from. It takes your own id types, and keeps what
people did (clicks, plays, purchases) apart from what they said (ratings), so a model for one can't
be fitted on the other.

```rust
use recommend::Interactions;

fn main() -> recommend::Result<()> {
    let plays = Interactions::implicit([("ana", "dune"), ("ana", "alien"), ("ben", "dune")]);
    println!("{} users, {} items", plays.n_users(), plays.n_items());

    let ratings = Interactions::explicit([("ana", "dune", 5.0), ("ben", "dune", 3.5)])?;
    println!("{} ratings", ratings.n_interactions());
    Ok(())
}
```

## Roadmap

- **Implicit feedback:** popularity, item neighbours and ranking metrics first, then EASE and ALS
- **Explicit feedback:** a bias baseline, matrix factorisation and rating metrics
- **Hybrid:** models that also use what you know about users and items
- **Sequential:** what comes next in a session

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
