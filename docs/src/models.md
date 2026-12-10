# Models

Each model is two types: a *config* holding the settings, such as `EASE`, and
the *fitted* model it returns, such as `FittedEASE`. Settings are set with
`with_` methods and checked when fitting:

```rust,ignore
let model = EASE::new().with_l2(250.0).fit(&data)?;
```

Fitting the same config on other data gives a second, independent model, and a
config has no `recommend` method, so asking an unfitted model for anything
doesn't compile.

The pages that follow explain what each model learns, how it scores, and when
it does well or badly. The notation is the same throughout:

| Symbol | Meaning |
|---|---|
| $U_i$ | the people who chose item $i$ |
| $I_u$ | the items person $u$ chose |
| $h$ | the history being recommended for |
| $n$ | the number of items |
| $s(i)$ | item $i$'s score for the history |

All of them are deterministic: the same data, settings and seed give the same
model, however many cores fit it.
