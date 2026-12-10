# Ratings: Bias and BiasedMF

The ratings models predict what someone would rate an item, from the ratings
they have given. They implement `Predict<I>` rather than `Recommend<I>`, and fit
on [explicit](interactions.md#what-people-said) interactions:

```rust,ignore
{{#rustdoc_include ../../examples/ratings.rs:bias}}
```

`predict` takes the person's ratings so far and the items to predict, and
gives one prediction per item, in order. Like the recommending models, they
work from what they are given, so a newcomer's ratings are enough.

There is always a prediction, even for a newcomer with no ratings or an unknown
item: the less is known, the closer it is to the average. Predictions stay
within the lowest and highest rating in the data. Ratings of unknown items, and
ones that aren't finite, are ignored, and if an item is rated twice the later
rating counts.

## Bias

`Bias` adds up the average rating, how generous the person is and how good the
item is, and nothing about taste:

$$
\hat r_{ui} = \mu + b_u + b_i
$$

The biases minimise the squared error, plus `l2` times their squares:

$$
\sum_{(u,i)} (r_{ui} - \mu - b_u - b_i)^2 + \lambda \left( \sum_u b_u^2 + \sum_i b_i^2 \right)
$$

With people and items taking turns, each bias has a closed form, the average
of what is left to explain, shrunk towards 0:

$$
b_i = \frac{\sum_{u \in U_i} (r_{ui} - \mu - b_u)}{|U_i| + \lambda}
$$

So $\lambda$, `l2`, works like $\lambda$ extra ratings of exactly the average
for every person and item, 5 by default. Someone with two ratings is judged
mostly by the average, and someone with two hundred by their own.

It is the baseline: a model that can't beat it has learned nothing about taste.

## BiasedMF

`BiasedMF` adds taste: a few factors for every person and item, as in
[`ALS`](als.md):

$$
\hat r_{ui} = \mu + b_u + b_i + x_u \cdot y_i
$$

This is biased matrix factorisation, the model known from the Netflix Prize,
fitted by alternating least squares. It minimises

$$
\sum_{(u,i)} (r_{ui} - \hat r_{ui})^2
\;+\; \lambda \sum_{v} (n_v + 50) \lVert x_v \rVert^2
\;+\; 5 \sum_{v} b_v^2
$$

over every person and item $v$, where $n_v$ is how many ratings they have. The
50 pulls everyone's factors towards 0 as if they had 50 more ratings, so anyone
or anything with few ratings is predicted from biases more than from taste.

`l2`, 0.05 by default, is the setting to tune. It suits ratings from 1 to 5,
and grows with the scale: for 0 to 100, start from about 1. It has 32 factors
and 10 iterations by default, and a seed for its random start.

## How well they do

Measure them with `evaluate_ratings`, which reports the root mean squared error
and the mean absolute error over every rating in the test data:

```rust,ignore
{{#rustdoc_include ../../examples/ratings.rs:evaluate}}
```

| Data | Model | RMSE | MAE | Fit |
|---|---|---|---|---|
| MovieLens 1M | `Bias` | 0.921 | 0.724 | 0.04 s |
| | `BiasedMF` | 0.874 | 0.684 | 0.19 s |
| MovieLens 20M | `Bias` | 0.861 | 0.656 | 0.70 s |
| | `BiasedMF` | 0.791 | 0.599 | 3.8 s |

Python's Surprise, on the same MovieLens 1M split, has an RMSE of 0.890 with
its SVD's default settings and 0.869 with the best of three others. `BiasedMF`
reaches 0.870 with an `l2` of 0.06.

## Ratings don't recommend

It is tempting to recommend the items with the highest predicted rating. It
usually works worse than the recommending models: what people choose to rate at
all says more about what they will choose next than how they rate it. So the
ratings models have no `recommend`. To recommend from ratings, fit a
recommending model on the items people rated highly, such as 4 and up.

`BiasedMF`'s predictions match a NumPy version fitted from start to finish, to
1e-6.
