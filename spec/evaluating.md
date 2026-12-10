---
code: [src/evaluate.rs, src/lib.rs]
tests: [tests/evaluate.rs]
---
# Evaluating

Check whether a model finds the items people went on to choose.

## How it works
Split the rows by time, fit on the past, and compare the model's top k for each user with what they
chose next. Splitting the rows at one moment is the cleanest test. Holding out each user's last
items, with `split_last`, is the common alternative. The report has recall, hit rate, NDCG, how
many different items were recommended, how popular and how novel they were, how unevenly
recommendations were spread over the catalogue, and how many users were scored and skipped.

New items, which aren't in the training data, have their own function, and so does the very next
item, for models where order matters. The first compares the model's k best new items with the new
ones each user went on to choose.

## Rules
- An item is relevant if the user chose it in the test data, hadn't before, and it is in the
  training data. When measuring new items, it isn't. When
  measuring the next item, only the first one in the test data is.
- Recall divides by all of a user's relevant items, even when there are more than k.
- Hit rate is the share of users with at least one relevant item in their k. For the next item, it
  is the same as recall.
- NDCG divides by the best possible list of k.
- All three are averaged over users, so a busy user counts as much as a quiet one.
- The number of items recommended counts each item once, however many users it was recommended to.
- An item's popularity is the share of training users who chose it. The report's popularity is the
  average over every recommendation, not over users, and it is 0 if nothing was recommended.
- Novelty is `-log2` of an item's popularity, in bits, averaged the same way. An item nobody in
  training chose counts as if one user had, so it stays finite.
- Concentration is the Gini index of how many times each item was recommended, over the training
  items (the new items in the test data, for new items) and anything else recommended. Items never
  recommended count as 0. It is 0 when all are recommended equally, 1 when one item gets everything.
- Only the lists of users who were scored count towards these.
- Users with no history or no relevant items are skipped and counted.
- It uses every core, and the result is the same however many there are.
- If every user is skipped, it is an error, not a score of 0.

## Tuning
There is no tuning function: it is a loop over settings, shown in the crate docs. Settings are
chosen on a validation set held out of the training data, with `split_last` called a second time,
and the winner is fitted again on all of the training data before the test. The test data is used
once, at the end.

## People the model hasn't seen
Also shown in the crate docs, not a function. Fit on some people and keep the others back. The
`train` given to `evaluate` is the fitted rows plus each newcomer's first items, and `test` is the
rest of theirs. Nothing else is needed, because models recommend from a history.

## Not obvious
- A tuning function would only wrap a few lines of plain Rust and hide which split it used.
- Choosing the best of many settings on the test data makes the result look better than it is.
- Accuracy alone can't tell a model that recommends the same hits to everyone from one that finds
  each person something less obvious. The number of items, novelty and concentration can. On ml-1m,
  `ALS` reaches 1,206 films with 3.09 bits of novelty and a concentration of 0.89, and `RP3beta`
  338 with 1.88 and 0.99.
- The number of items counts one recommendation the same as thousands. Concentration doesn't.
- Serendipity, diversity and surprise are left out. Serendipity has no agreed definition, and the
  other two need a distance between items, which interactions don't give.
- Models always rank everything they know. Ranking a small random sample is faster, but can put a
  worse model ahead.
- There is no random split, because it lets the model learn from the future.
- There are no timestamps in `Interactions` and no time-cutoff split. Rows come oldest first, so
  cutting them at one moment is `split_at` on the caller's own rows, and decay by age is a weight.
- A blend of `NextItem` with an order-free part, as in SLIST, was tried on ml-1m. At its best it
  raised the hit rate@10 from 0.277 to 0.285, within noise and no more than tuning `decay` gains,
  so it isn't offered.
