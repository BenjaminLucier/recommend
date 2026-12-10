# ItemKNN and RP3beta

Both models find, for each item, the items most like it, its *neighbours*, and
recommend the neighbours of what is in the history. They differ in how they
measure "like". Both are fast to fit, cheap to run, and easy to explain: "people
who chose this also chose that".

```rust,ignore
{{#rustdoc_include ../../examples/neighbours.rs:data}}
```

## ItemKNN

Two items are similar when the same people chose them. `ItemKNN` measures this
with the cosine of their sets of people:

$$
\text{sim}(a, b) = \frac{|U_a \cap U_b|}{\sqrt{|U_a| \, |U_b|}}
$$

It is 1 when exactly the same people chose both and 0 when nobody chose both.
Dividing by the two items' popularity stops a hit from being similar to
everything just because everyone chose it.

Each item keeps its `n_neighbors` most similar items, 20 by default. An item's
score is the sum of its similarities to the items in the history that have it as
a neighbour:

$$
s(i) = \sum_{j \in h,\; i \in N(j)} \text{sim}(j, i)
$$

```rust,ignore
{{#rustdoc_include ../../examples/neighbours.rs:item_knn}}
```

```text
ItemKNN: stalker 0.816, titanic 0.707
```

Stalker and Solaris share two of Solaris's three viewers: $2/\sqrt{3 \cdot 2} =
0.816$. Titanic shares all three, but six people saw it: $3/\sqrt{3 \cdot 6} =
0.707$. The cosine still gives the hit a high score, as everyone chose it.

More neighbours reach more items, through weaker links. An item can only be
recommended if it is among the neighbours of something in the history, so a
history of rare items may get a short list. Give it a
[fallback](recommending.md#fallbacks).

## RP3beta

`RP3beta` scores the neighbours as a short random walk would. From an item, it
steps to someone who chose it, then to another item they chose, each step
picked at random. Ana and Ben chose three films each, so each step from them has
a chance of a third; Cleo chose two:

```mermaid
flowchart LR
    A[Solaris] -- "1/3 each" --> P1[Ana] & P2[Ben] & P3[Cleo]
    P1 -- "1/3 each" --> T[Titanic] & S[Stalker]
    P2 -- "1/3 each" --> T & S
    P3 -- "1/2" --> T
```

The chance of reaching $b$ from $a$, with each step's chance raised to the power
$\alpha$, and divided by $b$'s popularity to the power $\beta$, is how similar
$b$ is to $a$:

$$
\text{sim}(a, b) = \frac{1}{|U_b|^{\beta}} \sum_{u \in U_a \cap U_b}
\left( \frac{1}{|U_a|} \cdot \frac{1}{|I_u|} \right)^{\alpha}
$$

This is RP3beta, from Paudel and others, *Updatable, Accurate, Diverse, and
Scalable Recommendations for Interactive Applications* (2017). Two things make
it differ from `ItemKNN`:

- **Busy people count for less.** Someone who chose 500 items links each pair of
  them much less than someone who chose 5, through $1/|I_u|$.
- **$\beta$ holds hits back.** At 0 the walk favours popular items, as most
  walks end at them. Raising it pushes them down.

```rust,ignore
{{#rustdoc_include ../../examples/neighbours.rs:rp3beta}}
```

```text
RP3beta, beta 0: titanic 1.075, stalker 0.667
RP3beta, beta 0.5: stalker 0.471, titanic 0.439
RP3beta, beta 1: stalker 0.333, titanic 0.179
```

`beta` is the setting to tune, and the right value depends on the data. On
MovieLens 0.5, the default, did best. On Gowalla check-ins, split by time, 0
found three times as much: popular places are where people go next. `alpha`,
0.5 by default, matters less. Each item keeps 100 neighbours by default.

## Cost

Fitting compares every pair of items within each person's history, so the time
grows with the square of the longest histories. A few bots or extreme users can
dominate it; consider dropping them first. Memory grows with the number of
items times the neighbours each keeps.

## Checked against

`ItemKNN`'s similarities match Python's
[implicit](https://github.com/benfred/implicit) `CosineRecommender`, and both
models' scores match SciPy's sparse matrices, to 1e-9 on MovieLens.
