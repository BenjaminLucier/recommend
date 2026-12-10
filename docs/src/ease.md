# EASE

`EASE` learns a weight from every item to every other, all at once, and scores
an item by adding up the weights from the history:

$$
s(i) = \sum_{j \in h} B_{ji}
$$

Where [`ItemKNN`](neighbours.md) looks at two items at a time, `EASE` weighs
them together. Items that say the same thing about someone share the credit,
and an item can speak *against* another, with a negative weight.

```rust,ignore
{{#rustdoc_include ../../examples/ease.rs:fit}}
```

Everyone who watched Alien and something else went to Aliens or Heat. Ronin's
only viewer came from Heat, so for an Alien fan Ronin's score is below 0, and
`EASE` doesn't suggest it at all.

## How the weights are found

This is EASE, from Steck's *Embarrassingly Shallow Autoencoders for Sparse
Data* (2019). Put everyone's history in a matrix $X$, a row per person and a
column per item, with a 1 where they chose it. The weights are the ones that
best rebuild every history from itself, with a penalty on their size, when no
item may be used to predict itself:

$$
\min_B \; \lVert X - XB \rVert^2 + \lambda \lVert B \rVert^2
\quad \text{with } B_{ii} = 0
$$

It has a closed form. With $G = X^\top X$, which counts the people each pair of
items shares,

$$
P = (G + \lambda I)^{-1}, \qquad B_{ij} = -\frac{P_{ij}}{P_{jj}}
$$

and $B_{ii} = 0$. So fitting is one matrix inverse, with no learning rate, no
epochs and no random start.

$\lambda$ is `l2`, 500 by default. It is measured in people: links between
items with far fewer people than this count for little. It is the one setting
to tune; try 100 to 1,000, and less for small data.

Only items with a score above 0 are recommended: for the rest, the history says
nothing or speaks against them. An empty history gets nothing, so give it a
[fallback](recommending.md#fallbacks).

## Size

The weights are a full $n \times n$ matrix, so `EASE` is for catalogues of up
to tens of thousands of items, with any number of people. For $n$ items,
fitting takes time growing with $n^3$ and up to about $24n^2$ bytes, and the
fitted model keeps $4n^2$: for 20,000 items, 9.6 GB to fit and 1.6 GB to keep.

Above 20,000 items it refuses, rather than taking the machine down:

```rust,ignore
{{#rustdoc_include ../../examples/ease.rs:limit}}
```

Raise the limit with `with_max_items` if you have the memory. Save a fitted
`EASE` in a binary format: JSON is more than three times the size.

Fitting uses every core through rayon's global thread pool.

## When to use it

`EASE` was the most accurate model here on both MovieLens datasets, by a clear
margin. It is the first choice when the catalogue fits. Beyond that, use
[ALS](als.md).

Its scores match NumPy's matrix inverse to 1e-5, as the fitted weights are kept
as `f32`.
