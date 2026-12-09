---
code: [src/interactions.rs, src/feedback.rs, src/ids.rs, src/check.rs, src/error.rs]
tests: [tests/interactions.rs]
---
# Interactions

Who interacted with what, or who rated what. Every model learns from this.

## How it works
Interactions are built from rows, oldest first, using the caller's own user and item ids. They are
either implicit (what people did) or explicit (ratings), and the type says which.

## Rules
- Each user's items keep the order of the rows.
- An implicit pair that repeats counts once, where it first appears.
- A NaN or infinite rating is refused.
- Rating the same item twice is refused.
- Asking for an unknown user gives nothing, not an empty list.
- No rows at all is allowed. Models refuse it when fitted.
- `split_last(n)` moves each user's last n items into a second set, but leaves everyone at least
  their first. Users and items keep their order, and each set has only the ones it uses.

## Not obvious
- `split_last` still lets a model learn from what others did after a user's held-out items. Splitting
  the rows at one moment avoids that, and needs no helper.
- An item with no rating is unknown, not rated 0. An item with no click is a weak sign of no
  interest.
- Two ratings for one item are refused because the right answer depends on the data: the latest, or
  the mean.
