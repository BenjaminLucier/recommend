//! `ALS`: factors for every user and item, weights, and items nobody has chosen yet.
//! Run with `cargo run --example als`.

use recommend::{ALS, Fit, Interactions, Recommend, Result};

fn main() -> Result<()> {
    // ANCHOR: fit
    // Plays, with how many times. Weights only change ALS.
    let plays = Interactions::weighted([
        ("ana", "alien", 4.0),
        ("ana", "dune", 1.0),
        ("ben", "alien", 2.0),
        ("ben", "dune", 3.0),
        ("cleo", "heat", 5.0),
        ("cleo", "ronin", 1.0),
        ("dan", "heat", 1.0),
        ("dan", "ronin", 2.0),
    ])?;
    // Small data wants fewer factors and a stronger penalty than the defaults, which suit big
    // catalogues.
    let model = ALS::new()
        .with_n_factors(2)
        .with_l2(0.003)
        .with_unobserved_weight(0.3)
        .fit(&plays)?;
    let for_you = model.recommend(&["alien"], 1);
    // ANCHOR_END: fit
    assert_eq!(*for_you[0].item, "dune");

    // ANCHOR: new_items
    // Arrival is new: nobody has played it. Its tags place it with what people did play.
    let model = model.with_new_items([
        ("alien", vec!["sci-fi", "horror"]),
        ("dune", vec!["sci-fi"]),
        ("heat", vec!["crime"]),
        ("ronin", vec!["crime"]),
        ("arrival", vec!["sci-fi"]),
    ])?;
    // Only the new items, for a list of their own.
    let new = ["arrival"];
    let fresh: Vec<_> = model
        .rank(&["alien", "dune"])
        .filter(|r| new.contains(r.item))
        .collect();
    // ANCHOR_END: new_items
    assert_eq!(*fresh[0].item, "arrival");
    Ok(())
}
