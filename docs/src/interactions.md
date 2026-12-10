# Interactions

`Interactions` holds who interacted with what. Every model learns from it, and
every evaluation reads from it. It is built from rows, using your own user and
item ids, in the order you give them.

There are two kinds, and the type says which:

| Kind | Constructor | What it holds | Type |
|---|---|---|---|
| Implicit | `implicit((user, item))` | what people did: plays, clicks, purchases, visits | `Interactions<U, I>` |
| Implicit, weighted | `weighted((user, item, weight))` | the same, with how much | `Interactions<U, I>` |
| Explicit | `explicit((user, item, rating))` | what people said: ratings | `Interactions<U, I, Explicit>` |

The models that recommend take implicit interactions, and the
[ratings models](ratings.md) take explicit ones. Passing the wrong kind
doesn't compile.

## What people did

```rust,ignore
{{#rustdoc_include ../../examples/interactions.rs:implicit}}
```

A pair that repeats is one interaction, where it first appears, with a weight
of how many times it appears. Asking for a user who isn't there gives `None`,
not an empty history, so a typo in an id can't pass for someone with no
activity.

## How much

When the rows say how much, such as minutes listened or the number of a
product bought, give the weight with each row:

```rust,ignore
{{#rustdoc_include ../../examples/interactions.rs:weighted}}
```

Repeats add up their weights. A weight must be finite and above 0; the error
names the first row that isn't.

Only [ALS](als.md) uses weights, as how much a choice counts. The other models
only see whether there was an interaction, so for them a weight changes
nothing.

## What people said

```rust,ignore
{{#rustdoc_include ../../examples/interactions.rs:explicit}}
```

A rating must be finite, and rating the same item twice is refused, because
the right answer depends on the data: the latest rating, or the average. Decide
which before building the interactions.

An item someone hasn't rated is unknown, not rated 0. That is the difference
from implicit data, where an item someone never chose is a weak sign that they
don't want it.

## Ids

Ids are your own types, cloned into the interactions once. Anything that
implements `Clone + Eq + Hash` works. Numbers are the cheapest, and strings are
the easiest to read. Inside, each id becomes a number, in the order it first
appears, and the models work with those.

```rust,ignore
{{#rustdoc_include ../../examples/interactions.rs:owned}}
```

`users()` and `items()` give the ids in the order they first appeared.

## Order

Each user's items keep the order of the rows. Give the rows oldest first, as
they happened. Most models ignore the order, but [NextItem](next-item.md) uses
it to learn what comes next, and the splits below rely on it.

## Splitting off a test set

To measure a model, fit it on the past and test it on what came after.
[Evaluating](evaluating.md) explains why the way you split matters. There are
two ways, and neither needs timestamps in `Interactions`.

**Everyone at one moment.** Cut the rows at a point in time before building the
interactions. This is the cleanest test, because the model can't learn anything
from after the cut:

```rust,ignore
{{#rustdoc_include ../../examples/interactions.rs:cutoff}}
```

**Each person's last items.** `split_last(n)` moves each user's last `n` items
into a second set. Everyone keeps at least their first item, so everyone tested
has a history to recommend from:

```rust,ignore
{{#rustdoc_include ../../examples/interactions.rs:split_last}}
```

It is the common choice when most people's activity falls in a short time, as
with MovieLens, where one cut would leave few people to test. Its weakness is
that the model still learns from other people's activity after someone's last
items. Use it to compare models, not to predict how a model will do live.

## Why there are no timestamps

Timestamps would allow a cut in time and a decay with age. Rows already come
oldest first, so a cut is `split_at` on your own rows, as above, and decay with
age is a weight you work out from your own times. Keeping time out of
`Interactions` keeps it small, and keeps the choice of what time means (event
time, upload time, a user's local day) with you.
