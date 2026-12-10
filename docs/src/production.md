# In production

A recommender in production is usually two parts: a job that fits a model from
the latest data and saves it, and a service that loads it and answers requests.

```mermaid
flowchart LR
    DB[(events)] -- "fit, check, save<br/>daily or hourly" --> F[saved model]
    F -- "load" --> M["Arc&lt;model&gt;"]
    H["someone's<br/>latest history"] --> M
    M -- "rank, filter, take" --> R[their list]
```

## The service

Everything a request needs is the person's history, read fresh from your own
store. Because models recommend from a history rather than a user id, what
someone did a minute ago counts straight away, and newcomers need nothing
special. Fitting again only adds what the model learns from everyone's new
activity: new items, and new links between items.

```rust,ignore
{{#rustdoc_include ../../examples/production.rs:service}}
```

```rust,ignore
{{#rustdoc_include ../../examples/production.rs:use}}
```

A few things to note:

- **Share one model.** Fitted models are `Send + Sync`. Put one in an `Arc` and
  give every handler a clone of the `Arc`, not the model.
- **Filter the ranking.** Stock, a category, an age rating, what someone has
  hidden or already bought elsewhere: `filter` on `rank` handles them all. The
  ranking is lazy, so this costs little more than a list.
- **Always have a fallback.** `Popularity` behind the main model gives newcomers
  something and fills short lists.
- **Collect before an `.await`.** A ranking borrows the model and isn't `Send`.
  Collect the items you need first. Recommending takes tens to hundreds of
  microseconds, so there is no need to move it off an async runtime's threads.

## Fitting

Fitting reads the whole dataset, so run it as a job, not in the service. On
MovieLens 20M, 8 million interactions, the models fit in 2 to 16 seconds on an
Apple M4 Max. Fitting uses rayon's global thread pool, so it takes every core unless
you size the pool.

Before replacing the live model, [evaluate](evaluating.md) the new one against
the old on the latest held-out data, and keep the old one if the new one is
worse. A bad import or a bot can change a model more than a week of real
activity.

[Save](saving.md) with a binary format for big models, and load it at start-up
or when a new file appears. A model saved by one version of the crate keeps
loading in later ones.

## Items that change

- **New items** can't be recommended until the next fit, except by
  [`ALS`](als.md#new-items), which adds them from tags in a fraction of a second.
  Filter them into a slot of their own, or they will seldom be seen.
- **Removed items** are best left in the model and filtered out of the ranking,
  so the next fit doesn't have to happen at once.

## Searching and browsing

`score` puts items from elsewhere in the model's order: search results, a
category page, or candidates from another system. Items the model has nothing to
say for come back as `None`; keep them, in their original order, after the rest.
See [Recommending](recommending.md#scoring-items-from-elsewhere).

## Memory

The fitted models keep, for $n$ items:

| Model | Keeps |
|---|---|
| `Popularity` | $n$ counts |
| `ItemKNN`, `RP3beta` | $n$ times the number of neighbours |
| `EASE`, `NextItem` | $4n^2$ bytes: 1.6 GB for 20,000 items |
| `ALS` | $n$ times the number of factors, as `f32` |
| `Bias`, `BiasedMF` | $n$ biases, and factors for `BiasedMF` |

Plus your item ids, once each.
