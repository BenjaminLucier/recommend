---
code: [src/traits.rs, src/popularity.rs, src/item_knn.rs, src/ease.rs, src/scored.rs]
tests: [tests/popularity.rs, tests/item_knn.rs, tests/ease.rs]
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

`EASE` learns a weight from every item to every other, all together. An item's score is the sum of
the weights from the items in the history. It is for catalogues of up to tens of thousands of items.

## Rules
- Items in the history are never recommended.
- Items the model doesn't know are ignored, and repeats in the history count once.
- The list is shorter than asked when the model has nothing more to suggest. It is never padded.
- Fitting on no interactions is refused.
- Ties go to the item that appeared first in the data.
- A model for implicit feedback can't be fitted on ratings: it doesn't compile.
- `ItemKNN` keeps each item's 20 nearest neighbours unless told otherwise. An item is never its own
  neighbour.
- `ItemKNN` and `EASE` have nothing for an empty history.
- `EASE` only recommends items with a score above 0.
- `EASE` refuses more than 20,000 items unless told otherwise.

## Not obvious
`EASE` has an item limit because its memory grows with the square of the catalogue. Without one, a
million items would take the machine down instead of giving an error.

Neighbours are kept per item in the history, as Python's implicit does. An item can only be
recommended if it is among the nearest neighbours of something in the history.
