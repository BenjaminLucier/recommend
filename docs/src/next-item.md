# NextItem

`NextItem` learns what people choose next, from the items they chose just
before. Where the other models treat a history as a set, it reads it in order,
and the last few items count most.

```rust,ignore
{{#rustdoc_include ../../examples/next_item.rs:fit}}
```

## Why order matters

Take six films watched round in a circle, each person three in a row. After 1
and 2 comes 3, but 0 goes with 1 and 2 just as often, so a model that ignores
order can't tell which comes next:

```rust,ignore
{{#rustdoc_include ../../examples/next_item.rs:evaluate}}
```

```text
NextItem: recall@1 1.000, hit rate@1 1.000, ...
EASE:     recall@1 0.500, hit rate@1 0.500, ...
```

On MovieLens 1M, with each person's last film held out, `NextItem` puts it in
the top 10 for 28% of people, `EASE` for 11% and `Popularity` for 4%. People
rate films in sittings, and what they rate next follows what they just rated.

## How it learns

Every step of every history is an example. Its input is the items just before
it, each weighted by how recent it was, and its target is the item chosen:

$$
r(k) = e^{-k/d}, \qquad k = 0, 1, 2, \dots, \lceil 5d \rceil - 1
$$

where $k$ counts back from the most recent item and $d$ is `decay`, 5 by
default. Items further back than $5d$ steps don't count. Put the inputs in a
matrix $S$, a row per step, and the targets in $T$. The weights are the ones
that predict the targets best, with a penalty:

$$
\min_W \; \lVert T - SW \rVert^2 + \lambda \lVert W \rVert^2
\qquad\Rightarrow\qquad
W = (S^\top S + \lambda I)^{-1} S^\top T
$$

To recommend, the history is weighted the same way, newest first, and an item's
score is the sum of the weights to it:

$$
s(i) = \sum_{k} r(k) \, W_{h_k i}
$$

where $h_k$ is the item $k$ steps back. An item that appears twice counts where
it last appears. Only items with a score above 0 are recommended.

This is the transition part of SLIST, from Choi and others, *Session-aware
Linear Item-Item Models for Session-based Recommendation* (2021). SLIST blends
it with an `EASE`-like part. That was tried here and left out: on MovieLens 1M
the blend moved the hit rate at 10 from 0.277 to 0.285 at best, which is within
noise and no more than tuning `decay` gains.

## Settings

- `l2`, 300 by default, is measured in steps: links seen in far fewer steps
  than this count for little. Try 100 to 1,000, and less for small data.
- `decay` sets how quickly older items stop counting. Raise it where sessions
  are long and slow, and lower it where only the last click matters. From 3 to 5
  did about as well on MovieLens.

Give each person's items oldest first, in `Interactions` and in the history.
Measure it with [`evaluate_next`](evaluating.md#the-next-item), which only
counts the very next item.

## Size

Like [`EASE`](ease.md), the weights are a full $n \times n$ matrix. Fitting
takes about $20n^2$ bytes and keeps $4n^2$, and more than 20,000 items is
refused unless you raise `with_max_items`.

Its scores match a NumPy version that builds every example, on MovieLens 1M.
