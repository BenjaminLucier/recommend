# Design

The crate is a handful of traits and the types that implement them. This page
explains how they fit together and why, for anyone writing a model of their own
or contributing.

```mermaid
flowchart LR
    D["Interactions&lt;U, I, F&gt;"] --> cfg["config<br/>EASE"]
    cfg -- "Fit::fit" --> fit["fitted<br/>FittedEASE"]
    fit -- "Recommend::rank" --> R["Ranking: Recommendation { item, score }"]
    fit -- "Predict::predict" --> P["Vec&lt;f64&gt;"]
```

## The traits

| Trait | Implemented by | Main method |
|---|---|---|
| `Fit<In>` | a config | `fit(&self, &In) -> Result<Self::Fitted>` |
| `Recommend<I>` | a fitted model | `rank(&self, history: &[I]) -> Ranking<'_, I>` |
| `Predict<I>` | a fitted ratings model | `predict(&self, ratings: &[(I, f64)], items: &[I]) -> Vec<f64>` |

**A config and a fitted model are two types.** The config holds the settings;
fitting it returns a new value holding what was learned. A config has no
`rank`, so recommending from an unfitted model doesn't compile, and fitting one
config on two datasets gives two independent models. Settings are checked when
fitting, so a bad one is an `InvalidParameter` error, never a panic.

**`Fit` is generic over its input.** A model implements `Fit` only for the data
it can use: the recommending models for `Interactions<U, I>`, the ratings models
for `Interactions<U, I, Explicit>`. Fitting a model on the wrong kind is a
compile error rather than a runtime flag. The feedback kind is a sealed trait,
`Feedback`, with two types, `Implicit` and `Explicit`.

**Fitting borrows the data**, so one dataset can fit many models, as in tuning.

**`Recommend` is generic over the item id.** The user id never reaches a model:
fitting reads histories, and recommending takes one. So `U` appears in
`Interactions` and nowhere else.

## One method to implement

`rank` is the only required method. Everything else is built on it:

| Method | Default |
|---|---|
| `recommend(history, k)` | the first `k` of `rank`, collected |
| `score(history, items)` | looks each item up in `rank`; the crate's models override it with a direct lookup |
| `rank_borrowed(history)` | copies the borrowed ids, then `rank` |
| `with_fallback(model)` | wraps both in `WithFallback` |

And every function that takes a model, such as `evaluate`, takes any
`Recommend`. So a model of your own gets them all:

```rust,ignore
{{#rustdoc_include ../../examples/own_model.rs:model}}
```

```rust,ignore
{{#rustdoc_include ../../examples/own_model.rs:use}}
```

## Rankings are lazy

`rank` returns a `Ranking<'a, I>`, a boxed iterator of `Recommendation`s that
borrows the model. Being an iterator, it is the only interface for filtering,
paging and stopping early: no filter settings, no query builder. Being lazy, a
model can stop as soon as the caller does. `ALS` uses this on big catalogues to
score only the items that could still make the list.

It is boxed so that `Recommend` can be used as a trait object, `dyn
Recommend<I>`, for a model chosen at run time. The cost is one allocation per
call. `rank_borrowed` and `with_fallback` need `Self: Sized`, so they aren't
available on a trait object; `rank`, `recommend` and `score` are.

A reference, `Box` or `Arc` of a model implements `Recommend` and `Predict`
itself, so code can take `impl Recommend<I>` and be given any of them.

## Determinism

The same data, settings and seed give the same model, to the bit, however many
cores fit it. Work is split into blocks of a fixed size and added up in a fixed
order, so the thread count can't change the rounding. Ties in a ranking go to
the item that appeared first in the data. This makes results reproducible and
tests exact.

## Checking against a reference

Every model is checked against a separate version on real data: Python's
implicit, or one written in NumPy or SciPy. The
[reference](https://github.com/BenjaminLucier/recommend/tree/main/reference)
folder holds them, and `just bench` runs them on MovieLens and Gowalla. The
tests in `tests/` check the behaviour this book describes through the public
API.

## What is left out, and why

The crate is small on purpose. Each of these was weighed and left out:

| Left out | Because |
|---|---|
| Recommending by user id | A history works for everyone, newcomers included; a stored id doesn't. |
| Timestamps in `Interactions` | Rows come oldest first, so a cut in time is `split_at`, and decay with age is a weight. |
| A random split | It lets a model learn from the future. |
| Sampled metrics | Ranking a sample can put a worse model ahead. |
| A tuning function, an experiment runner | A loop over settings is clearer, and shows which split it used. |
| A filter setting | Filtering the lazy ranking is as cheap, and takes any condition. |
| `similar_items` | A history of one item already gives it, from every model. |
| The full SLIST blend | It added no more than tuning `NextItem`'s `decay` on MovieLens 1M. |
| BPR, WARP and deep models | They learn by stochastic gradient descent from random samples, so they are slower to fit and harder to reproduce, and careful comparisons often find tuned simple models as good (Dacrema and others, 2019; Rendle and others, 2021). |
| Serving, feature pipelines, nearest-neighbour indexes | Other crates do them, and the models fit in a process. |

The [spec](https://github.com/BenjaminLucier/recommend/tree/main/spec) folder
records each rule the crate follows, with the reasons for the ones that aren't
obvious.
