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
- recall, NDCG, the number of items recommended, their popularity and novelty, and the
  concentration, from a separate NumPy version given the same recommendations

## Results

recommend and implicit 0.7.3 on an Apple M4 Max, 8 December 2026. Top 10, with every model's default
settings. `EASE` and `ALS` fit on every core, and everything else uses one thread. Peak memory is the
whole process, data included.

| dataset | model | recall@10 | NDCG@10 | items | novelty | concentration | fit | recommend, per user | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ml-1m | `Popularity` | 0.0419 | 0.0754 | 85 | 1.63 | 0.9951 | | | |
| | `ItemKNN` | 0.0681 | 0.0987 | 521 | 2.10 | 0.9823 | 0.13 s | 33 µs | 46 MB |
| | implicit's kNN | 0.0681 | 0.0987 | 522 | 2.10 | 0.9823 | 0.13 s | 19 µs | 102 MB |
| | `EASE` | 0.0871 | 0.1115 | 787 | 2.59 | 0.9467 | 0.26 s | 59 µs | 384 MB |
| | `RP3beta` | 0.0678 | 0.1011 | 338 | 1.88 | 0.9881 | 0.19 s | 100 µs | 51 MB |
| | `ALS` | 0.0763 | 0.0932 | 1,206 | 3.09 | 0.8939 | 0.20 s | 61 µs | 77 MB |
| ml-20m | `Popularity` | 0.0560 | 0.0647 | 126 | 1.92 | 0.9992 | | | |
| | `ItemKNN` | 0.0881 | 0.0974 | 2,943 | 2.71 | 0.9946 | 2.20 s | 29 µs | 668 MB |
| | implicit's kNN | 0.0881 | 0.0974 | 2,908 | 2.72 | 0.9946 | 2.23 s | 19 µs | 617 MB |
| | `EASE` | 0.1083 | 0.1171 | 2,497 | 3.33 | 0.9840 | 15.57 s | 284 µs | 7,800 MB |
| | `RP3beta` | 0.0874 | 0.0947 | 1,928 | 2.47 | 0.9964 | 3.02 s | 89 µs | 697 MB |
| | `ALS` | 0.0948 | 0.0991 | 1,945 | 3.56 | 0.9802 | 4.34 s | 191 µs | 1,077 MB |
| gowalla | `Popularity` | 0.0091 | 0.0076 | 24 | 5.88 | 1.0000 | | | |
| | `ItemKNN` | 0.0134 | 0.0111 | 156,827 | 15.53 | 0.9258 | 6.89 s | 61 µs | 865 MB |
| | implicit's kNN | 0.0133 | 0.0113 | 165,940 | 15.50 | 0.9178 | 9.37 s | 27 µs | 1,169 MB |
| | `RP3beta` | 0.0195 | 0.0154 | 219,155 | 15.73 | 0.8653 | 16.25 s | 178 µs | 2,364 MB |
| | `ALS` | 0.0314 | 0.0306 | 2,547 | 8.36 | 0.9997 | 10.30 s | 12,930 µs | 1,875 MB |

Items is how many different items were recommended to the users scored, novelty the average
`-log2` of a recommended item's share of training users, in bits, and concentration the Gini index
of how often each item was recommended, as `evaluate` reports them. On gowalla the kNNs spread out
over places almost nobody visited, while `ALS` keeps to a few thousand far more popular ones, about
7 bits less novel, and finds twice as much: people mostly go back to popular places. That is also
why `RP3beta` does best there with a `beta` of 0.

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
