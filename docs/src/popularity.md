# Popularity

`Popularity` recommends what most people chose, the same for everyone:

$$
s(i) = |U_i|
$$

the number of people who chose item $i$. It has no settings and learns nothing
about taste. Ties go to the item that appeared first in the data.

It has two jobs:

- **The baseline.** A model that can't beat it has learned nothing about
  taste. On MovieLens 1M it finds 4% of what people went on to choose in its
  top 10, against 9% for the best model here. On data where people mostly go
  back to the same few things, it can be hard to beat.
- **The fallback.** It is the one model with something for a person with no
  history, so it is the usual second half of
  [`with_fallback`](recommending.md#fallbacks).

It reaches very little of a catalogue: 85 films of 3,457 on MovieLens 1M, all
of them hits.
