# Reference

Checks the models and `evaluate` on real data, and times them next to Python's
[implicit](https://github.com/benfred/implicit). It isn't part of the published crate.

From the repository root, with [uv](https://docs.astral.sh/uv/) installed, on macOS or Linux:

```sh
just bench          # every dataset, about 310 MB to download the first time
just bench ml-1m    # one of ml-1m, ml-20m and gowalla
```

It fails if any of these differ by more than 1e-9, 1e-5 for `EASE`'s scores, or
1e-4 for `ALS`'s, as those two round to `f32`:

- each item's neighbour similarities, from implicit's `CosineRecommender`
- each user's `ItemKNN` scores, from multiplying the history and similarity matrices in SciPy
- each user's `EASE` scores, with NumPy's matrix inverse
- `RP3beta`'s neighbour similarities and each user's scores, from SciPy's sparse matrices, on ml-1m
  only
- each user's `NextItem` scores, from building every example in NumPy, on ml-1m
- each user's `ALS` scores, fitted from start to finish in NumPy, on ml-1m only, and on weighted
  data in the tests
- each user's scores for new items, fitted from start to finish in NumPy, on ml-1m only, to 1e-4
- `BiasedMF`'s predictions, fitted from start to finish in NumPy, on ml-1m only, to 1e-6
- RMSE and MAE, from a separate NumPy version given the same predictions
- recall and NDCG, from a separate NumPy version given the same recommendations

## Results

recommend and implicit 0.7.3 on an Apple M4 Max, 8 December 2026. Top 10, with every model's default
settings. `EASE` and `ALS` fit on every core, and everything else uses one thread. Peak memory is the
whole process, data included.

| dataset | model | recall@10 | NDCG@10 | fit | recommend, per user | peak memory |
| --- | --- | --- | --- | --- | --- | --- |
| ml-1m | `Popularity` | 0.0419 | 0.0754 | | | |
| | `ItemKNN` | 0.0681 | 0.0987 | 0.12 s | 34 µs | 37 MB |
| | implicit's kNN | 0.0681 | 0.0987 | 0.14 s | 20 µs | 102 MB |
| | `EASE` | 0.0871 | 0.1115 | 0.29 s | 59 µs | 374 MB |
| | `RP3beta` | 0.0678 | 0.1011 | 0.22 s | 113 µs | 50 MB |
| | `ALS` | 0.0763 | 0.0932 | 0.18 s | 60 µs | 58 MB |
| ml-20m | `Popularity` | 0.0560 | 0.0647 | | | |
| | `ItemKNN` | 0.0881 | 0.0974 | 2.06 s | 28 µs | 511 MB |
| | implicit's kNN | 0.0881 | 0.0974 | 2.26 s | 19 µs | 614 MB |
| | `EASE` | 0.1083 | 0.1171 | 14.89 s | 278 µs | 7,555 MB |
| | `RP3beta` | 0.0874 | 0.0947 | 2.81 s | 84 µs | 693 MB |
| | `ALS` | 0.0948 | 0.0991 | 3.93 s | 185 µs | 818 MB |
| gowalla | `Popularity` | 0.0091 | 0.0076 | | | |
| | `ItemKNN` | 0.0134 | 0.0111 | 5.12 s | 52 µs | 817 MB |
| | implicit's kNN | 0.0133 | 0.0113 | 9.30 s | 28 µs | 1,169 MB |
| | `RP3beta` | 0.0195 | 0.0154 | 15.10 s | 161 µs | 2,261 MB |
| | `ALS` | 0.0314 | 0.0306 | 9.68 s | 12,833 µs | 1,936 MB |

`EASE` isn't run on gowalla, which has far too many items for it.

`RP3beta`'s `beta` matters most. These are NDCG@10 with an `alpha` of 0.5:

| `beta` | ml-1m | ml-20m | gowalla |
| --- | --- | --- | --- |
| 0 | 0.0895 | | 0.0464 |
| 0.25 | | | 0.0390 |
| 0.5, the default | 0.1011 | 0.0947 | 0.0154 |
| 0.6 | | 0.0967 | |

On gowalla, popular places are where people go next, so holding them back hurts: with a `beta`
of 0, `RP3beta` beats `ALS`. Its fit there is slow because so many places share visitors.

Gowalla's visits repeat, so `ALS` counts a place visited more often for more: the square root of the
number of visits, by default. Ignoring them, with a `weight_power` of 0, gives 0.0297 and 0.0293.
Powers of 0.25, 0.75 and 1 give NDCGs of 0.0301, 0.0309 and 0.0305. The other models only see
whether someone went.

`ALS`'s defaults suit big catalogues. With an `l2` of 0.003 and an `unobserved_weight` of 0.3, its
NDCG is 0.101 on ml-1m and, for a tenth of the users, 0.108 on ml-20m.

On gowalla the two kNNs recommend slightly different items. Most places have few visitors, so many
neighbours tie for the last spots and each library keeps different ones. implicit also counts an
item as its own neighbour, and sometimes drops it in a tie and keeps another item instead.

### The next item

Every rating of ml-1m counts, and each user's last film is held out. Each model ranks every film,
and the hit rate is the share of users whose last film was in its top 10.

| model | hit rate@10 | NDCG@10 | fit |
| --- | --- | --- | --- |
| `Popularity` | 0.0363 | 0.0178 | |
| `EASE` | 0.1101 | 0.0545 | |
| `NextItem` | 0.2769 | 0.1636 | 0.34 s |

ml-20m has 26,744 films once every rating counts, more than `NextItem` takes by default.

### New items

A random tenth of the films are held out of training completely. `ALS` with default settings adds
them back from their tags, and its 10 best new films are compared with the ones each user liked.

| dataset | new films by | recall@10 | NDCG@10 | time to add |
| --- | --- | --- | --- | --- |
| ml-1m, 368 new films | the most chosen | 0.2825 | 0.3635 | |
| | `ALS`, genres and decade | 0.2067 | 0.2378 | under 0.01 s |
| ml-20m, 2,102 new films | the most chosen | 0.3295 | 0.3365 | |
| | `ALS`, genres and decade | 0.0882 | 0.0903 | 0.02 s |
| | `ALS`, and the tag genome | 0.3374 | 0.3696 | 0.36 s |

"The most chosen" is the same list for everyone, made from the test data. Nobody could know it for
films that are really new, so it is a high bar.

The tag genome describes films with up to 1,128 tags, such as "dystopia". It is partly made from
people's reviews and ratings, so a film that is really new would have less to go on.

### Ratings

Every rating, with each user's last fifth as the test data, and default settings.

| dataset | model | RMSE | MAE | fit |
| --- | --- | --- | --- | --- |
| ml-1m | `Bias` | 0.9206 | 0.7236 | 0.04 s |
| | `BiasedMF` | 0.8737 | 0.6841 | 0.19 s |
| ml-20m | `Bias` | 0.8608 | 0.6555 | 0.70 s |
| | `BiasedMF` | 0.7907 | 0.5992 | 3.78 s |

Python's Surprise 1.1.5, run once on the same ml-1m split: its SVD has an RMSE of 0.8902 with default
settings and 0.8686 with the best of three others. `BiasedMF` reaches 0.870 with an `l2` of 0.06.

## Datasets

| dataset | training data | split |
| --- | --- | --- |
| [ml-1m](https://grouplens.org/datasets/movielens/1m/) | 6,038 users, 3,457 films, 462,672 ratings of 4 and up | each user's last fifth |
| [ml-20m](https://grouplens.org/datasets/movielens/20m/) | 138,287 users, 17,766 films, 8,051,620 ratings of 4 and up | each user's last fifth |
| [gowalla](https://snap.stanford.edu/data/loc-Gowalla.html) | 101,761 users, 1,191,772 places, 3,598,609 visits | the last tenth, by time |

Most MovieLens users rate everything in one sitting, so one cut in time would leave few to score.
Splitting each user separately lets a model learn from other people's future, so use the MovieLens
numbers to compare models, not to predict live results. Gowalla is split as `evaluate` advises.

The datasets have their own terms. They are downloaded, never committed.
