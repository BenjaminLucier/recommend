---
code: [src/traits.rs, src/popularity.rs]
tests: [tests/popularity.rs]
---
# Recommending

Fit a model on interactions, then ask it for the best items for someone.

## How it works
A model recommends from a history: the items someone has interacted with. It doesn't need to know
who they are, so new users and today's activity work without fitting again.

`Popularity` ranks items by how many users they have. It is the baseline to beat, and a fallback
for people with no history.

## Rules
- Items in the history are never recommended.
- Items the model doesn't know are ignored, and repeats in the history count once.
- The list is shorter than asked when the model has nothing more to suggest. It is never padded.
- Fitting on no interactions is refused.
- Ties go to the item that appeared first in the data.
- A model for implicit feedback can't be fitted on ratings: it doesn't compile.
