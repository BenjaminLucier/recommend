# recommend

This crate is recommender systems for Rust: a few strong models behind one
interface, and evaluation that is hard to get wrong.

**Polars to production.** It picks up where a dataframe library such as Polars
hands off, at plain rows of who did what, and aims to cover everything from
there to recommendations running in production, in Rust. It is the sibling of
[predict](https://benjaminlucier.github.io/predict/), which does the same for machine learning on
feature data.

Four ideas guide it:

- **A history, not a user id.** Every model recommends from a list of items
  someone has chosen. They needn't have been in the data the model learned
  from, so new people and what someone did a minute ago work without fitting
  again.
- **A few strong models.** Each one is here because it holds its own against
  the rest on real data, and each is checked against a NumPy or SciPy version
  to many decimal places. There are six models that recommend and two that
  predict ratings, not sixty.
- **Honest evaluation.** Every item a model knows is ranked, not a sample, and
  the docs steer you towards splits that don't let a model see the future.
  Reports say how many people were skipped, and how far a model reaches past
  the hits.
- **Plain Rust.** Your own id types, iterators instead of query builders, the
  kind of feedback in the type, no Python runtime, and no C or BLAS libraries
  to install. Fitting uses every core, and gives the same model however many
  there are.

It is in early development: every `0.0.x` release may break the API. A model
saved by one release keeps loading in later ones, from 0.0.13 on.

## How to read this book

[Getting started](getting-started.md) goes from rows to recommendations and a
first score in one page. The user guide then takes each step in turn: the data,
asking a model for items, which model to use and how each one works, measuring
a model, choosing its settings, and saving it. [In production](production.md)
puts it together for a service. The architecture pages explain the design for
anyone writing a model of their own or contributing.

The API reference is on [docs.rs](https://docs.rs/recommend). The rules each
part follows, and why, are in the repository's
[spec](https://github.com/BenjaminLucier/recommend/tree/main/spec) folder.

## What a recommender does

A recommender guesses what someone will choose next from what they and
everyone else chose before. The data is a list of who interacted with what:
plays, clicks, purchases, check-ins, or ratings. There are no features
describing the items or the people, only the interactions themselves. Two
films are alike, to a recommender, when the same people watch them.

```mermaid
flowchart LR
    R["rows<br/>(user, item)"] --> D[Interactions]
    D -- "fit" --> M[fitted model]
    H["someone's history"] --> M
    M -- "rank" --> L["items, best first"]
```

Most of the work is in the left half: getting the rows into the right shape and
order, and measuring a model honestly before trusting it. The models
themselves are a few lines to use.
