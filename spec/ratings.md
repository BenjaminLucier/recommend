---
code: [src/traits.rs, src/models/bias.rs, src/models/biased_mf.rs, src/models/ratings.rs, src/evaluate.rs]
tests: [tests/ratings.rs]
---
# Ratings

Predict what someone would rate an item, from the ratings they have given.

## How it works
`Bias` adds up the average rating, how generous the person is and how good the item is. It is the
baseline to beat. `BiasedMF` adds taste: a few factors for every person and item.

Both work out the person's side from the ratings they are given, so new people work without fitting
again.

## Rules
- There is always a prediction, even for a new person or an unknown item. The less is known, the
  closer it is to the average.
- Predictions stay within the lowest and highest rating in the data.
- Ratings of unknown items, and ones that are NaN or infinite, are ignored.
- If an item is rated twice, the later rating counts.
- Ratings models can't be fitted on implicit feedback: it doesn't compile.
- RMSE and MAE are averages over ratings, and count new people and items.
- `BiasedMF` gives the same model for the same data, settings and seed, however many cores there are.

## Not obvious
- Ratings models don't recommend. What people choose to rate at all says more about what they will
  choose next than how they rate it. Fit the other models on what people rated highly instead.
- `BiasedMF` pulls factors towards 0 as if everyone had 50 more ratings. With that and
  `l2` tuned, it is as accurate on MovieLens 1M as a tuned SVD from Python's Surprise.
