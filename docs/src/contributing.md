# Development

How to build, check and contribute is in
[CONTRIBUTING.md](https://github.com/BenjaminLucier/recommend/blob/main/CONTRIBUTING.md):
the toolchain, the commands CI runs, and how pull requests and commit messages
are written.

The repository has four kinds of documentation, each with one job:

| Where | What | Checked by |
|---|---|---|
| `docs/` | this book: how to use the crate and why it works as it does | `just book`, which builds it |
| `src/` | the API reference on docs.rs, with examples | doc tests |
| `spec/` | the rules each part follows, and the reasons for the surprising ones | the tests it lists |
| `reference/` | the benchmarks and the NumPy and SciPy versions of each model | `just bench` |

Code shown in the book lives in `examples/`, and each example checks what the
page says about it with `assert!`. `just check` runs them all, so the book can't
drift from the code. Run one with `cargo run --example <name>`.

A change to how something behaves updates the spec, the rustdoc and the book
in the same pull request.

## Building the book

It needs [mdBook](https://rust-lang.github.io/mdBook/) with its Mermaid and
KaTeX preprocessors:

```sh
cargo install --locked mdbook@0.5.4 mdbook-mermaid@0.17.1 mdbook-katex@0.10.0
mdbook serve docs --open
```

`mdbook serve` rebuilds and reloads as you edit.
