---
code: [src/traits.rs, src/models/popularity.rs, src/models/item_knn.rs, src/models/rp3beta.rs, src/models/item_neighbors.rs, src/models/ease.rs, src/models/next_item.rs, src/models/item_weights.rs, src/models/als.rs, src/models/als/longest_first.rs, src/models/new_items.rs, src/fallback.rs, src/scored.rs]
tests: [tests/popularity.rs, tests/item_knn.rs, tests/rp3beta.rs, tests/ease.rs, tests/next_item.rs, tests/als.rs, tests/production.rs]
---
# Recommending

Fit a model on interactions, then ask it for the best items for someone.

## How it works
A model recommends from a history: the items someone has interacted with. It doesn't need to know
who they are, so new users and today's activity work without fitting again.

`Popularity` ranks items by how many users they have. It is the baseline to beat, and a fallback
for people with no history.

`ItemKNN` finds items that share users. Two items are similar when many of the people who chose one
chose the other, measured by cosine similarity. An item's score is the sum of its similarities to
the items in the history.

`RP3beta` finds items the same way, but weighs them as a short random walk would: from an item to
someone who chose it, then to something else they chose. Someone who chose many items links each
pair less, and a popular item is held back by its popularity to the power `beta`.

`EASE` learns a weight from every item to every other, all together. An item's score is the sum of
the weights from the items in the history. It is for catalogues of up to tens of thousands of items.

`NextItem` uses the order of the history. Every step of every history in the data is an example: the
items just before it, the most recent counting most, and the item chosen. It learns weights from
each item to every other that predict the chosen item best. It has the same size limit as `EASE`.

`ALS` learns a short list of factors for every user and item, and keeps the items'. To recommend, it
works out factors for the history and scores every item against them. It is for catalogues too big
for `EASE`. A heavier interaction counts for more when fitting: the square root of its weight, unless
told otherwise.

A fitted `ALS` can add new items, which nobody has chosen yet, from tags such as genres. It learns
from the items it knows what each tag says about taste, and guesses the new items' factors. There is
no need to fit again.

A model can also give its whole ranking as an iterator, best first, for callers to filter or page
through. A fallback model carries on when the first has no more.

A model can score a list of items from elsewhere, such as search results, so callers can put them in
order. Each gets the score the ranking gives it, or none.

## Rules
- Items in the history are never recommended.
- Items the model doesn't know are ignored, and repeats in the history count once.
- The list is shorter than asked when the model has nothing more to suggest. It is never padded,
  unless there is a fallback.
- A list of k is the start of the ranking.
- An item's score is its score in the ranking, or none if the ranking doesn't list it: it is
  unknown, in the history, or not suggested.
- A history of borrowed items, such as `&str` for a model of `String`s, ranks as the owned items
  would.
- A fallback's items come after the model's own, and never repeat them.
- A reference, `Box` or `Arc` of a model recommends and scores exactly as the model does.
- Fitted models can be shared between threads.
- Fitting on no interactions is refused.
- Ties go to the item that appeared first in the data.
- A model for implicit feedback can't be fitted on ratings: it doesn't compile.
- `ItemKNN` keeps each item's 20 nearest neighbours unless told otherwise, and `RP3beta` 100. An
  item is never its own neighbour.
- `ItemKNN`, `RP3beta`, `EASE`, `NextItem` and `ALS` have nothing for an empty history.
- `EASE`, `NextItem` and `ALS` only recommend items with a score above 0.
- `NextItem` only uses the last `5 * decay` items of a history, and a repeated item counts where
  it last appears.
- `EASE` and `NextItem` refuse more than 20,000 items unless told otherwise.
- A new item is only added if it shares a tag with an item the model knows. Once added it is like
  any other, and counts in histories.
- An item tagged twice gets both lots of tags, and repeated tags count once.
- Adding new items is refused if no item the model knows has a tag.
- `ALS` gives the same model for the same data, settings and seed, however many cores there are.

## Not obvious
`ALS`'s defaults suit big catalogues. On small ones they do worse than tuned settings, but `EASE` is
the better choice there anyway.

`ALS` counts the square root of a weight, not the weight. On Gowalla check-ins, powers from 0.5 to 1
did about as well, about 6% better than ignoring weights, and the square root keeps a few huge
counts, such as plays of one song, from swamping the rest. A history has no weights, so each item in
it counts as 1.

`RP3beta`'s `beta` decides most. On MovieLens 0.5 did best, a little better than `ItemKNN` on ml-1m
and a little worse on ml-20m. On Gowalla check-ins, split by time, 0 did three times as well as 0.5
and better than `ALS`: popular places are where people go next. The default is 0.5, which is never
far behind `ItemKNN`.

`ALS` doesn't score every item of a big catalogue to recommend. From 10,000 items it scores the
items with the longest factors first: no item can score more than its length times the user's, so
once the best so far beat that for the next item, they are final. On gowalla's 1.2 million places it
scores about 4,000, and recommends 94 times faster. The ranking is exactly what scoring every item
would give, and `score` works its products out the same way, so the two agree. Below 10,000 items
nearly all of them have to be scored anyway, and scoring them in one go is quicker.

`NextItem` is the transition half of SLIST. The other half, which is like `EASE`, made it no better
on MovieLens 1M, so it was left out. Tried again with the whole blend, the hit rate@10 went from
0.277 to 0.285 at best: within noise, and no more than tuning `decay` gains.

There is no `similar_items`. A history of one item already gives what goes with it, for every model,
and for `ItemKNN` and `RP3beta` that is the item's neighbours by similarity. A second way to ask
would only differ in returning a list instead of a ranking.

Tags are only used for new items. Pulling every item's factors towards its tags while fitting was
tried on MovieLens 1M: it barely helped, and often made rare films worse.

New items seldom reach the top of a list, so give them a place of their own by filtering the
ranking. Counting popular items for more when learning tags moves new ones up, but made the list
less accurate with genres.

Scoring a list looks each item up in the model's scores, rather than going through the ranking, for
every model in the crate. A model of someone else's gets the default, which goes through the
ranking.

Borrowed histories are copied before ranking. Looking items up without copying would need every
model, including people's own, to do the lookup, and would stop models being used as
`dyn Recommend`. The copies are quick next to the ranking.

There is no filter setting. The ranking is lazy, so filtering it costs little more than asking for a
list, and callers already know how iterators work.

A fallback's scores are lowered so its best is level with the model's worst. Otherwise `Popularity`'s
counts would jump ahead of similarities for anyone who sorts by score.

`EASE` has an item limit because its memory grows with the square of the catalogue. Without one, a
million items would take the machine down instead of giving an error.

Neighbours are kept per item in the history, as Python's implicit does. An item can only be
recommended if it is among the nearest neighbours of something in the history.
