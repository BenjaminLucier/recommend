---
code: [src/evaluate.rs]
tests: [tests/evaluate.rs]
---
# Evaluating

Check whether a model finds the items people went on to choose.

## How it works
Split the rows by time, fit on the past, and compare the model's top k for each user with what they
chose next. Splitting the rows at one moment is the cleanest test. Holding out each user's last
items, with `split_last`, is the common alternative. The report has recall, hit rate, NDCG, and how
many users were scored and skipped.

New items, which aren't in the training data, have their own function, and so does the very next item, for models where order matters. The first compares the model's k best
new items with the new ones each user went on to choose.

## Rules
- An item is relevant if the user chose it in the test data, hadn't before, and it is in the
  training data. When measuring new items, it isn't. When
  measuring the next item, only the first one in the test data is.
- Recall divides by all of a user's relevant items, even when there are more than k.
- Hit rate is the share of users with at least one relevant item in their k. For the next item, it
  is the same as recall.
- NDCG divides by the best possible list of k.
- All three are averaged over users, so a busy user counts as much as a quiet one.
- Users with no history or no relevant items are skipped and counted.
- It uses every core, and the result is the same however many there are.
- If every user is skipped, it is an error, not a score of 0.

## Not obvious
- Models always rank everything they know. Ranking a small random sample is faster, but can put a
  worse model ahead.
- There is no random split, because it lets the model learn from the future.
