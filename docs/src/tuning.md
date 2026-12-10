# Tuning and new people

Two common questions need no function of their own, only `split_last`,
`evaluate` and a loop: which settings to use, and how a model does for people
it has never seen.

## Choosing settings

Choose settings on a *validation* set held out of the training data, never on
the test data. The best of many tries on the test data looks better than it is:
some of its lead is luck that won't repeat.

```mermaid
flowchart LR
    TR["train"] -- split_last --> V["fit on,<br/>validate on"] -- "each setting" --> B[best]
    B -- "fit on train,<br/>score on test once" --> S[score]
```

Hold out each person's last item twice. Try each setting on the inner split,
then fit the winner on all of the training data for the final score:

```rust,ignore
{{#rustdoc_include ../../examples/tuning.rs:tuning}}
```

Each setting is a full fit and evaluation, so try a few values far apart first,
then look closer around the best. With several settings, nest the loops or use
`flat_map` over their pairs.

Which measure to pick the winner by is your call. NDCG rewards finding things
near the top. If the breadth measures matter to you, look at them too: the most
accurate setting can also be the one that recommends the fewest items.

The settings worth tuning, by model:

| Model | Setting | Try |
|---|---|---|
| `ItemKNN` | `n_neighbors` | 10 to 200 |
| `RP3beta` | `beta` | 0 to 1 |
| `EASE` | `l2` | 100 to 1,000; less for small data |
| `NextItem` | `l2`, `decay` | 100 to 1,000; 2 to 10 |
| `ALS` | `l2`, `unobserved_weight` | together, from 0.0003 and 0.1 or 0.003 and 0.3 |
| `BiasedMF` | `l2` | around 0.05, for ratings from 1 to 5 |

There is no tuning function because it would only wrap these few lines, and it
would hide which split it used.

## People the model hasn't seen

Models recommend from a history, so they work for people who weren't in the
data they were fitted on. To measure that, fit on some people and keep the
others back. Each newcomer shows the model their first items, and it has to find
the rest.

`evaluate` takes each person's history from its `train` argument, so pass it the
rows the model was fitted on with the newcomers' first items added:

```rust,ignore
{{#rustdoc_include ../../examples/tuning.rs:unseen}}
```

The popularity and novelty in the report then count everyone, newcomers
included.
