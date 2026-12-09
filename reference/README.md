# Reference

Checks `ItemKNN` and `evaluate` on real data, and times them next to Python's
[implicit](https://github.com/benfred/implicit). It isn't part of the published crate.

From the repository root, with [uv](https://docs.astral.sh/uv/) installed, on macOS or Linux:

```sh
just bench          # every dataset, about 310 MB to download the first time
just bench ml-1m    # one of ml-1m, ml-20m and gowalla
```

It fails if any of these differ by more than 1e-9:

- each item's neighbour similarities, from implicit's `CosineRecommender`
- each user's scores, from multiplying the history and similarity matrices in SciPy
- recall and NDCG, from a separate NumPy version given the same recommendations

## Results

recommend 0.0.1 and implicit 0.7.3 on an Apple M4 Max, 8 December 2026. Top 10, 20 neighbours, one
thread each. Peak memory is the whole process, data included.

| dataset | model | recall@10 | NDCG@10 | fit | recommend, per user | peak memory |
| --- | --- | --- | --- | --- | --- | --- |
| ml-1m | `Popularity` | 0.0419 | 0.0754 | | | |
| | `ItemKNN` | 0.0681 | 0.0987 | 0.12 s | 33 µs | 33 MB |
| | implicit | 0.0681 | 0.0987 | 0.14 s | 20 µs | 102 MB |
| ml-20m | `Popularity` | 0.0560 | 0.0647 | | | |
| | `ItemKNN` | 0.0881 | 0.0974 | 2.10 s | 27 µs | 496 MB |
| | implicit | 0.0881 | 0.0974 | 2.41 s | 19 µs | 616 MB |
| gowalla | `Popularity` | 0.0091 | 0.0076 | | | |
| | `ItemKNN` | 0.0134 | 0.0111 | 5.80 s | 49 µs | 822 MB |
| | implicit | 0.0133 | 0.0113 | 9.62 s | 29 µs | 1,170 MB |

On gowalla the two recommend slightly different items. Most places have few visitors, so many
neighbours tie for the last spots and each library keeps different ones. implicit also counts an
item as its own neighbour, and sometimes drops it in a tie and keeps another item instead.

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
