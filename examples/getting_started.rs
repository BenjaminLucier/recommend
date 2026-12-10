//! From rows of who watched what to recommendations, and a check that they beat the baseline.
//! Run with `cargo run --example getting_started`.

use recommend::{Fit, Interactions, ItemKNN, Popularity, Recommend, Result, evaluate};

fn main() -> Result<()> {
    // ANCHOR: data
    // Who watched what, oldest first. Ids can be any type: strings here, numbers in most apps.
    let events = [
        ("ana", "alien"),
        ("ana", "dune"),
        ("ben", "alien"),
        ("ben", "dune"),
        ("cleo", "heat"),
        ("cleo", "ronin"),
        ("dan", "heat"),
        ("eve", "alien"),
        ("dan", "ronin"),
        ("eve", "dune"),
    ];
    // Fit on the past and test on what came after: the last two rows.
    let (past, recent) = events.split_at(8);
    let train = Interactions::implicit(past.iter().copied());
    let test = Interactions::implicit(recent.iter().copied());
    // ANCHOR_END: data

    // ANCHOR: recommend
    let model = ItemKNN::new().fit(&train)?;

    // Recommendations come from a history, not a user id: this person needn't be in the data.
    for recommendation in model.recommend(&["heat"], 10) {
        println!("{} {:.3}", recommendation.item, recommendation.score);
    }
    // ANCHOR_END: recommend
    assert_eq!(model.recommend(&["heat"], 10)[0].item, &"ronin");

    // ANCHOR: evaluate
    let baseline = Popularity::new().fit(&train)?;
    println!("ItemKNN:    {}", evaluate(&model, &train, &test, 1)?);
    println!("Popularity: {}", evaluate(&baseline, &train, &test, 1)?);
    // ANCHOR_END: evaluate
    assert_eq!(evaluate(&model, &train, &test, 1)?.recall, 1.0);
    assert_eq!(evaluate(&baseline, &train, &test, 1)?.recall, 0.5);
    Ok(())
}
