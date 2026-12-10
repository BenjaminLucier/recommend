//! Measuring a model on what people went on to choose.
//! Run with `cargo run --example evaluating`.

use recommend::{
    ALS, Fit, Interactions, ItemKNN, Popularity, Result, evaluate, evaluate_new_items,
};

fn main() -> Result<()> {
    // ANCHOR: evaluate
    // Oldest first.
    let events = [
        ("ana", "alien"),
        ("ben", "heat"),
        ("ana", "dune"),
        ("ben", "ronin"),
        ("cleo", "alien"),
        ("dan", "heat"),
        ("cleo", "dune"),
        // The cut: everything below happened later.
        ("dan", "ronin"),
        ("ana", "arrival"),
        ("cleo", "arrival"),
        ("eve", "dune"),
    ];
    let (past, future) = events.split_at(7);
    let train = Interactions::implicit(past.iter().copied());
    let test = Interactions::implicit(future.iter().copied());

    let model = ItemKNN::new().fit(&train)?;
    let report = evaluate(&model, &train, &test, 2)?;
    println!("{report}");
    // ANCHOR_END: evaluate
    // Dan finds Ronin. Arrival isn't in train, so it can't count; Eve has no history.
    assert_eq!(
        (report.recall, report.n_users, report.n_skipped),
        (1.0, 1, 3)
    );
    let popular = evaluate(&Popularity::new().fit(&train)?, &train, &test, 2)?;
    assert_eq!(popular.recall, 0.0);

    // ANCHOR: new_items
    // Arrival is new. Add it to ALS from its tags, then measure only new items.
    let tags = [
        ("alien", vec!["sci-fi"]),
        ("dune", vec!["sci-fi"]),
        ("heat", vec!["crime"]),
        ("ronin", vec!["crime"]),
        ("arrival", vec!["sci-fi"]),
    ];
    let als = ALS::new()
        .with_n_factors(2)
        .fit(&train)?
        .with_new_items(tags)?;
    let report = evaluate_new_items(&als, &train, &test, 1)?;
    // ANCHOR_END: new_items
    println!("new items: {report}");
    assert_eq!((report.recall, report.n_users), (1.0, 2));
    Ok(())
}
