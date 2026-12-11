# Contributing

Thanks for helping out! Bug reports, ideas and pull requests are welcome.

## Before you start

- **Bugs and small fixes:** a PR is welcome, ideally with a failing test.
- **Features and larger changes:** please open an issue first so we can agree
  on the approach before you spend time on it.
- Keep PRs small and focused, and justify every new dependency.
- By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Building

You need Rust 1.88 or newer. `cargo test` builds and tests everything.

With [just](https://just.systems/), `just check` runs the checks below, apart from the semver check.
It needs [cargo-nextest](https://nexte.st/),
[cargo-deny](https://embarkstudios.github.io/cargo-deny/), [zizmor](https://docs.zizmor.sh/) and,
for the book, [mdBook](https://rust-lang.github.io/mdBook/) with its Mermaid and KaTeX
preprocessors:

```sh
cargo install --locked mdbook@0.5.4 mdbook-mermaid@0.17.1 mdbook-katex@0.10.0
```

`mdbook serve docs --open` previews the book with live reload.

## Checks

CI runs the following, and all must pass:

```sh
cargo fmt --all --check
cargo clippy --all-targets --all-features --locked -- -D warnings
cargo test --all-features --locked
cargo +1.88 check --all-features --locked
RUSTDOCFLAGS="--cfg docsrs -D warnings" cargo +nightly doc --no-deps --all-features --locked
cargo semver-checks check-release
cargo publish --dry-run --locked
cargo deny --locked check
mdbook build docs
cargo run --all-features --example <each example>
```

Tests run on Linux, macOS and Windows. zizmor checks `.github/workflows/`.

## How the code is organised

- [`docs/`](docs/src/README.md) is the book: how to use the crate and why it works as it does. Code
  shown in it lives in `examples/`, where each example asserts what the page says.
- [`spec/`](spec/README.md) says how each feature behaves. A change in behaviour changes its page, and
  the book, in the same PR.
- Tests live in `tests/` and use only the public API.
- [`reference/`](reference/README.md) checks and times the models on real data. CI doesn't run it.

## Commit messages and PR titles

Commits follow [Conventional Commits](https://www.conventionalcommits.org/),
since the changelog is generated from them: `feat:` for new behaviour, `fix:`
for bugs, and `docs`, `refactor`, `test`, `perf`, `ci` or `chore` for the
rest. Mark breaking changes with `!`, as in `feat!: ...`.

PRs are squash-merged, so the **PR title** becomes the commit message, and CI
checks that it is a Conventional Commit.

## Who decides

This project is maintained by one person, who reviews every change and makes
the final call on direction. That's a matter of scale, not a closed door: if
you contribute regularly and want a bigger role, such as reviewing, owning a
part of the code or helping steer it, say so in an issue. This section will
change as the project gains maintainers.

## License

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this project by you shall be licensed under the
project's license (`MIT OR Apache-2.0`), as defined in the Apache-2.0
license, without any additional terms or conditions.
There is no CLA and no sign-off requirement.
