# ALS

`ALS` learns a short list of numbers, called *factors*, for every person and
item, so that a person's factors match those of the items they choose. Their
product is the score:

$$
s(i) = x_h \cdot y_i
$$

where $y_i$ are item $i$'s factors and $x_h$ the factors that fit the history
best. Factors are a compressed description of taste: one might end up meaning
"science fiction", another "made before 1980", though nothing names them.

Its memory grows with the number of items, not their square, so it is the model
for catalogues too big for [`EASE`](ease.md). It is also the one that uses
[weights](interactions.md#how-much), and the one that can add items nobody has
chosen yet.

```rust,ignore
{{#rustdoc_include ../../examples/als.rs:fit}}
```

## What it minimises

This is matrix factorisation for implicit feedback by alternating least
squares, iALS: Hu, Koren and Volinsky (2008), with the penalty from Rendle and
others, *Revisiting the Performance of iALS on Item Recommendation Benchmarks*
(2021). With $c_{ui}$ how much a choice counts, it minimises

$$
\sum_{(u,i)\ \text{chosen}} c_{ui} (1 - x_u \cdot y_i)^2
\;+\; \alpha_0 \sum_{u, i} (x_u \cdot y_i)^2
\;+\; \lambda \sum_u \nu_u \lVert x_u \rVert^2
\;+\; \lambda \sum_i \nu_i \lVert y_i \rVert^2
$$

- The first part pulls the products of what people chose towards 1.
- The second pulls everything else towards 0, but only a little:
  $\alpha_0$ is `unobserved_weight`, 0.1 by default. Not choosing an item is a
  weak sign, as most people never see most items.
- The last two keep factors small. $\lambda$ is `l2`, scaled for each person
  and item by $\nu$: their choices' weights added up, plus $\alpha_0$ times the
  number of items (or people).

Fitting holds the items' factors fixed and solves for every person's exactly,
then the other way round, `n_iterations` times, 8 by default. Each solve is a
small system of equations, the size of the number of factors.

## Recommending from a history

The fitted model keeps only the items' factors. To recommend, it solves the
same equations for the history it is given, with each item counting 1, and
scores every item against the result. So a newcomer gets recommendations as
good as someone who was in the data, without fitting again.

On a big catalogue it doesn't score every item. From 10,000 items it scores
the items with the longest factors first: an item can score no more than its
length times the person's, so once the best found so far beat that for the next
item, the list is final. On Gowalla's 1.2 million places it scores about 4,000
and recommends 94 times faster, with exactly the list scoring every item would
give.

## Weights

A choice counts as its weight to the power `weight_power`, 0.5 by default:

$$
c_{ui} = w_{ui}^{p}
$$

The square root makes something done four times count twice, and keeps a few
huge counts, such as one song played 2,000 times, from swamping the rest. On
Gowalla, powers from 0.5 to 1 found about 6% more than ignoring weights, at 0.

## Settings

The defaults suit big catalogues: 64 factors, an `l2` of 0.0003 and an
`unobserved_weight` of 0.1. For up to tens of thousands of items, try an
`unobserved_weight` of 0.3 and an `l2` of 0.003; on MovieLens 1M that raises
its NDCG at 10 from 0.093 to 0.101. Tune `l2` and `unobserved_weight` together.
More factors tell finer tastes apart and take longer.

The random starting factors come from `with_seed`. The same data, settings and
seed give the same model, however many cores there are.

## New items

An item nobody has chosen has no factors, so no model that learns from choices
alone can recommend it. `with_new_items` adds them from tags, such as genres,
a director or a brand. It learns from the items it knows what each tag says
about taste, and guesses the new items' factors from theirs:

```rust,ignore
{{#rustdoc_include ../../examples/als.rs:new_items}}
```

Once added, a new item is like any other, and counts in histories. There is no
need to fit again.

New items seldom reach the top of a list, as little is known about them. To
make sure people see some, give them a place of their own by filtering the
ranking, as above, and measure that list with
[`evaluate_new_items`](evaluating.md#new-items).

The more the tags say, the better. On MovieLens 20M, genres and decade found a
quarter as much as the most-chosen new films; the tag genome's 1,128 tags beat
them.

## Checked against

Each person's scores match `ALS` fitted from start to finish in NumPy to 1e-4,
as factors are kept as `f32`, on MovieLens 1M and on weighted data.
