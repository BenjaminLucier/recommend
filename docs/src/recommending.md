# Recommending

A fitted model implements `Recommend<I>`, where `I` is the item id type. Every
method takes a *history*: the items someone has chosen, oldest first.

| Method | Gives | For |
|---|---|---|
| `recommend(history, k)` | a `Vec` of the best `k` | a list to show |
| `rank(history)` | an iterator over everything, best first | filtering, paging |
| `score(history, items)` | a score for each of `items`, or `None` | ordering items from elsewhere |
| `rank_borrowed(history)` | `rank` for borrowed ids, such as `&str` | not copying ids by hand |
| `with_fallback(model)` | a model that carries on with another | newcomers, short lists |

Each result is a `Recommendation`: the item, borrowed from the model, and its
score. Scores only compare within one model and one history. Their scale
differs from model to model.

## The rules every model follows

- Items in the history are never recommended.
- Items the model doesn't know are ignored, and repeats in the history count
  once.
- A list is shorter than asked when the model has nothing more to suggest. It
  is never padded, unless there is a fallback.
- Ties go to the item that appeared first in the data, so the same model and
  history always give the same list.

## A list

```rust,ignore
{{#rustdoc_include ../../examples/recommending.rs:recommend}}
```

`recommend` is the start of `rank`, collected. A history of one item gives what
goes with it, for a "more like this" list; for `ItemKNN` and `RP3beta` those
are the item's nearest neighbours.

## Filtering and paging

`rank` is an iterator over everything the model suggests, best first, and it
does the work as it is read. So the usual iterator methods leave out items,
page through them and stop early:

```rust,ignore
{{#rustdoc_include ../../examples/recommending.rs:rank}}
```

There is no filter setting on the models. Filtering the ranking costs little
more than asking for a list, and it takes any condition you can write in Rust:
stock, a category, an age rating, what someone has hidden.

`rank` returns a `Ranking`, a boxed iterator that borrows the model. It isn't
`Send`, so collect it before an `.await`.

## Borrowed ids

A model of `String`s would need a history of `String`s. `rank_borrowed` takes
anything the ids can be borrowed as, such as `&str`:

```rust,ignore
{{#rustdoc_include ../../examples/recommending.rs:borrowed}}
```

## Scoring items from elsewhere

Search results, a category page or a list from another system can be put in
the model's order for someone. `score` gives each item its score in the
ranking, in the order given, or `None` when the model has nothing to say for
it: the item is unknown, in the history, or not suggested at all.

```rust,ignore
{{#rustdoc_include ../../examples/recommending.rs:score}}
```

Scoring looks each item up, so it doesn't have to go through the whole
ranking.

## More like this

```rust,ignore
{{#rustdoc_include ../../examples/recommending.rs:more_like_this}}
```

## Fallbacks

Some models have nothing for an empty history, and some run out: `EASE`, `ALS`
and `NextItem` only suggest items with a score above 0, and the neighbour
models only reach their items' neighbours. `with_fallback` carries on with a
second model when the first has no more:

```rust,ignore
{{#rustdoc_include ../../examples/recommending.rs:fallback}}
```

The fallback's items come after the model's own and never repeat them. Their
scores are lowered so that its best is level with the model's worst, so a list
stays sorted by score. `Popularity` is the usual fallback.

## Choosing a model at run time and sharing it

A reference, `Box` or `Arc` of a model recommends exactly as the model does. A
model chosen at run time is a `Box<dyn Recommend<I>>`, and can still have a
fallback. Every fitted model is `Send + Sync`, so one model can serve every
thread of a web server through an `Arc`. Add `+ Send + Sync` to the trait
object to keep that:

```rust,ignore
{{#rustdoc_include ../../examples/recommending.rs:dyn}}
```

## A model of your own

`Recommend` is an ordinary trait. A model of your own only has to implement
`rank`; `recommend`, `score`, `rank_borrowed` and `with_fallback` come with it,
and so does `evaluate`. See [Design](design.md).
