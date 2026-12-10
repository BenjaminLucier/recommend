# Choosing a model

Start with `Popularity`, as the score to beat, and one model from the chart
below. Then [evaluate](evaluating.md) both on your own data: which model wins
depends on it more than on anything in this page.

```mermaid
flowchart TD
    A{"Ratings, and you want<br/>predicted ratings?"} -- yes --> R["BiasedMF<br/>(Bias as the baseline)"]
    A -- no --> B{"Does the order of<br/>a history matter?"}
    B -- "yes: sessions, series,<br/>what comes next" --> N[NextItem]
    B -- no --> C{"How many items?"}
    C -- "up to tens of thousands" --> E[EASE]
    C -- "more" --> D["ALS, and RP3beta"]
```

| Model | What it learns | Good for | Size | Setting to tune |
|---|---|---|---|---|
| [`Popularity`](popularity.md) | how many people chose each item | the baseline; newcomers | any | none |
| [`ItemKNN`](neighbours.md) | which items share people | a quick, explainable start; "more like this" | any | `n_neighbors` |
| [`RP3beta`](neighbours.md) | the same, with popular items held back | the same, tuned to how much hits matter | any | `beta` |
| [`EASE`](ease.md) | a weight from every item to every other | accuracy on up to tens of thousands of items | memory grows with items² | `l2` |
| [`NextItem`](next-item.md) | what follows what | sessions, series, the next click | like `EASE` | `l2`, `decay` |
| [`ALS`](als.md) | a few factors for every item | big catalogues; weights; new items from tags | memory grows with items | `l2`, `unobserved_weight` |
| [`Bias`](ratings.md) | how good an item is, how generous a person is | the ratings baseline | any | `l2` |
| [`BiasedMF`](ratings.md) | the same, plus taste | predicting ratings | any | `l2` |

## On real data

These are the models with their default settings, measured with
[`evaluate`](evaluating.md) at 10 recommendations. MovieLens is split by each
person's last fifth and Gowalla check-ins at one moment in time. They are from
the repository's
[reference](https://github.com/BenjaminLucier/recommend/tree/main/reference)
benchmarks, on an Apple M4 Max.

| Data | Model | Recall | NDCG | Items reached | Fit | Per person |
|---|---|---|---|---|---|---|
| MovieLens 1M | `Popularity` | 0.042 | 0.075 | 85 | | |
| 6,038 people, 3,457 films | `ItemKNN` | 0.068 | 0.099 | 521 | 0.13 s | 33 µs |
| | `RP3beta` | 0.068 | 0.101 | 338 | 0.19 s | 100 µs |
| | `ALS` | 0.076 | 0.093 | 1,206 | 0.18 s | 60 µs |
| | `EASE` | **0.087** | **0.112** | 787 | 0.26 s | 59 µs |
| MovieLens 20M | `Popularity` | 0.056 | 0.065 | 126 | | |
| 138,287 people, 17,766 films | `ItemKNN` | 0.088 | 0.097 | 2,943 | 2.2 s | 29 µs |
| | `RP3beta` | 0.087 | 0.095 | 1,928 | 3.0 s | 89 µs |
| | `ALS` | 0.095 | 0.099 | 1,945 | 4.1 s | 92 µs |
| | `EASE` | **0.108** | **0.117** | 2,497 | 15.6 s | 284 µs |
| Gowalla | `Popularity` | 0.009 | 0.008 | 24 | | |
| 101,761 people, 1.2 million places | `ItemKNN` | 0.013 | 0.011 | 156,827 | 6.9 s | 61 µs |
| | `RP3beta` | 0.020 | 0.015 | 219,155 | 16 s | 178 µs |
| | `ALS` | **0.031** | **0.031** | 2,547 | 11 s | 158 µs |

A few things stand out:

- **`EASE` is the most accurate where it fits.** On MovieLens 20M it takes 7.8
  GB to fit, and Gowalla's 1.2 million places are far too many for it.
- **Defaults aren't tuned for you.** `RP3beta` with a `beta` of 0 reaches an
  NDCG of 0.046 on Gowalla, three times its default and better than `ALS`,
  because people mostly go back to popular places. `ALS` with settings for a
  smaller catalogue reaches 0.101 on MovieLens 1M. [Tune](tuning.md) on your
  own data.
- **Accuracy isn't everything.** `ALS` reaches 1,206 films on MovieLens 1M,
  `RP3beta` 338. A model that recommends the same few hits to everyone can
  score well and still be dull. The report's breadth measures show this.
- **Order matters where it matters.** With each person's last film held out,
  `NextItem` puts it in the top 10 for 28% of people, against 11% for `EASE`.

## Ratings or choices?

If you have ratings, it is tempting to recommend the items with the highest
predicted rating. Usually it is better not to: what people choose to rate at
all says more about what they will choose next than how they rate it. Fit the
recommending models on the items people rated highly, and keep `BiasedMF` for
when you need the rating itself, such as to show "you'd rate this 4.2".
