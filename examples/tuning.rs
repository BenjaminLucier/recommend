//! Choosing settings on a validation set, and measuring people the model hasn't seen.
//! Run with `cargo run --example tuning`.

use std::ops::Range;

use recommend::{Fit, Interactions, RP3beta, Result, evaluate};

fn main() -> Result<()> {
    // ANCHOR: tuning
    // Two crowds: one watches horror, the other musicals. Oldest first.
    let histories = [
        ("ana", ["alien", "it", "saw", "jaws"]),
        ("ben", ["it", "alien", "jaws", "saw"]),
        ("cleo", ["saw", "jaws", "alien", "it"]),
        ("dan", ["grease", "cats", "annie", "hair"]),
        ("eve", ["cats", "hair", "grease", "annie"]),
        ("fay", ["annie", "grease", "hair", "cats"]),
        ("gus", ["alien", "grease", "jaws", "it"]),
    ];
    let data = Interactions::implicit(
        histories
            .iter()
            .flat_map(|(user, items)| items.iter().map(move |item| (*user, *item))),
    );
    // The test set is touched once, at the end. Settings are chosen on a second split.
    let (train, test) = data.split_last(1);
    let (fit_on, validate_on) = train.split_last(1);

    let mut tried = Vec::new();
    for beta in [0.0, 0.25, 0.5, 1.0] {
        let model = RP3beta::new().with_beta(beta).fit(&fit_on)?;
        tried.push((beta, evaluate(&model, &fit_on, &validate_on, 2)?));
    }
    let (beta, _) = tried
        .iter()
        .max_by(|(_, a), (_, b)| a.ndcg.total_cmp(&b.ndcg))
        .expect("at least one setting was tried");

    // The winner, fitted again on all of the training data.
    let model = RP3beta::new().with_beta(*beta).fit(&train)?;
    let report = evaluate(&model, &train, &test, 2)?;
    println!("beta {beta}: {report}");
    // ANCHOR_END: tuning
    assert_eq!((*beta, report.recall, report.n_users), (1.0, 1.0, 7));

    // ANCHOR: unseen
    // The model will only see the first four people.
    let histories = [
        ("ana", ["alien", "it", "saw", "jaws"]),
        ("ben", ["grease", "cats", "annie", "hair"]),
        ("cleo", ["saw", "jaws", "alien", "it"]),
        ("dan", ["cats", "hair", "grease", "annie"]),
        ("eve", ["it", "saw", "jaws", "alien"]),
        ("fay", ["hair", "annie", "cats", "grease"]),
    ];
    let (known, newcomers) = histories.split_at(4);
    // Each person's items at these steps, as rows.
    let rows = |people: &[(&'static str, [&'static str; 4])], steps: Range<usize>| -> Vec<_> {
        (people.iter())
            .flat_map(|(user, items)| items[steps.clone()].iter().map(move |item| (*user, *item)))
            .collect()
    };
    let model = RP3beta::new().fit(&Interactions::implicit(rows(known, 0..4)))?;

    // Each newcomer shows their first two items, and the model has to find the other two.
    let shown = Interactions::implicit(rows(known, 0..4).into_iter().chain(rows(newcomers, 0..2)));
    let hidden = Interactions::implicit(rows(newcomers, 2..4));
    let report = evaluate(&model, &shown, &hidden, 2)?;
    // ANCHOR_END: unseen
    assert_eq!((report.recall, report.n_users), (1.0, 2));
    Ok(())
}
