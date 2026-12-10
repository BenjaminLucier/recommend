# Evaluating

A recommender is only as good as the evidence that it works. `evaluate` fits
nothing: it takes a fitted model, the data it was fitted on, and what people
did next, and measures how much of what they did next the model would have
found.

```mermaid
flowchart LR
    T[train] -- fit --> M[model]
    T -- "each person's history" --> M
    M -- "top k" --> C{compare}
    X[test] -- "what they chose next" --> C
    C --> R[report]
```

```rust,ignore
{{#rustdoc_include ../../examples/evaluating.rs:evaluate}}
```

```text
recall@2 1.000, hit rate@2 1.000, NDCG@2 1.000, 1 item recommended, popularity 0.250,
novelty 2.00 bits, concentration 1.000 (1 user, 3 skipped)
```

## Who counts

For each person in `test`, the model gets their history from `train` and
recommends `k` items. An item is *relevant* if they chose it in `test`, hadn't
before, and it is in `train`: an item the model never saw can't be recommended,
so it would only lower every model's score alike.

People are *skipped*, and counted, when they have no history in `train` or no
relevant items. Above, Ana and Cleo went on to Arrival, which is new; Eve has
no history; Dan's Ronin is the one test that counts. If everyone is skipped, it
is an error, not a score of 0.

Every item a model knows is ranked, not a small random sample of them. Ranking
a sample of 100 is faster, but it can put a worse model ahead (Krichene and
Rendle, 2020).

## Splitting honestly

How the data is split matters as much as the model. A model fitted on data
that includes the future looks better than it will be live.

| Split | How | Honest? |
|---|---|---|
| Everyone at one moment | `split_at` on rows, oldest first | Yes: the model sees nothing after the cut |
| Each person's last items | [`split_last`](interactions.md#splitting-off-a-test-set) | Mostly: it can learn from others' later activity |
| Random | not provided | No: it learns from the future |

There is no random split. Use one moment where you can, and `split_last` where
most activity is bunched together, as in MovieLens. Its numbers are good for
comparing models, not for predicting live results.

## The report

A `RankingReport` has accuracy, breadth and counts. Each accuracy measure is
worked out per person and then averaged over people, so a busy person counts as
much as a quiet one. With $R_u$ the relevant items of person $u$ and $L_u$ their
list of $k$:

**Recall** is the share of relevant items found:

$$
\text{recall}_u = \frac{|L_u \cap R_u|}{|R_u|}
$$

It divides by all of them, even when there are more than $k$, so it can't reach
1 for someone with more than $k$.

**Hit rate** is the share of people with at least one relevant item in their
list.

**NDCG**, normalised discounted cumulative gain, is like recall, but finding an
item near the top counts for more. An item found at rank $r$, counting from 1,
is worth $1/\log_2(r+1)$, and the total is divided by the best possible list:

$$
\text{NDCG}_u = \frac{\sum_{r=1}^{k} [L_{u,r} \in R_u] \,/\, \log_2(r+1)}
{\sum_{r=1}^{\min(k, |R_u|)} 1 / \log_2(r+1)}
$$

Breadth asks whether a model finds each person something less obvious, or
gives everyone the same hits. Each one is worked out over every recommendation
made, not per person:

**Items recommended** counts the different items recommended to anyone: how
much of the catalogue a model reaches.

**Popularity** is the share of people in `train` who chose a recommended item,
averaged over every recommendation. Lower means less obvious.

**Novelty** is $-\log_2$ of that share, in bits, averaged the same way. An item
chosen by 1 person in 1,024 is worth 10 bits, one chosen by half of them 1 bit.
It rewards the long tail more than popularity does.

**Concentration** is the Gini index of how often each item was recommended,
over the items in `train` and anything else recommended:

$$
G = \frac{\sum_{j=1}^{m} (2j - m - 1)\, c_{(j)}}{(m - 1) \sum_j c_j}
$$

with the $m$ counts $c$ sorted from least to most. It is 0 when every item is
recommended equally often and 1 when one item gets them all. Unlike the count
of items, it tells a model that sends most of its recommendations to a few hits
from one that spreads them out.

**Users and skipped** say how many people the averages cover.

On MovieLens 1M, `ALS` reaches 1,206 films with 3.09 bits of novelty and a
concentration of 0.89; `RP3beta`, about as accurate, reaches 338 with 1.88 bits and
0.99. Accuracy alone can't tell them apart.

Libraries define these metrics differently, so only compare scores worked out
the same way.

## The next item

`evaluate_next` counts only each person's first item in `test`, so its hit rate,
which is the same as recall there, is the share of people whose very next item
was in the top `k`. Use it for [`NextItem`](next-item.md) and wherever order
matters, with `split_last(1)`.

## New items

`evaluate` ignores items that aren't in `train`, so it says nothing about new
items, and a model that recommends them is marked down. `evaluate_new_items`
does the opposite: only new items count, and the model's `k` best *new* items
are compared with the new ones each person went on to choose.

```rust,ignore
{{#rustdoc_include ../../examples/evaluating.rs:new_items}}
```

Evaluate [`ALS`](als.md) with `evaluate` before adding new items, and with
`evaluate_new_items` after.

## Ratings

`evaluate_ratings` measures the [ratings models](ratings.md). For each person in
`test`, the model gets their ratings from `train` and predicts the ones in
`test`. It reports the root mean squared error, where big misses count for
more, and the mean absolute error, both averaged over ratings, so people who
rate a lot count for more. New people and items count too.

## What isn't measured

Serendipity, diversity within a list and surprise are left out. Serendipity has
no agreed definition, and the other two need a distance between items, which
interactions don't give.

Every evaluation uses every core, and gives the same result however many there
are. Each metric matches a separate NumPy version, given the same
recommendations.
