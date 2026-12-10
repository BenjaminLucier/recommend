//! Predicting ratings with `Bias` and `BiasedMF`, and measuring how close they get.
//! Run with `cargo run --example ratings`.

use recommend::{Bias, BiasedMF, Fit, Interactions, Predict, Result, evaluate_ratings};

fn main() -> Result<()> {
    // ANCHOR: bias
    let ratings = Interactions::explicit([
        ("ana", "dune", 5.0),
        ("ana", "heat", 3.0),
        ("ben", "dune", 4.0),
        ("ben", "heat", 2.0),
        ("cleo", "heat", 4.0),
    ])?;
    let model = Bias::new().with_l2(0.1).fit(&ratings)?;

    // A newcomer's ratings so far, and the items to predict.
    let predicted = model.predict(&[("heat", 3.0)], &["dune", "unknown"]);
    // ANCHOR_END: bias
    println!("Bias: {predicted:.2?}");
    // Dune is better liked than Heat; an unknown item gets the average plus the person's bias.
    assert!(predicted[0] > predicted[1]);

    // ANCHOR: evaluate
    // The last rating each person gave is the test.
    let (train, test) = ratings.split_last(1);
    let bias = Bias::new().fit(&train)?;
    let mf = BiasedMF::new().with_n_factors(2).fit(&train)?;
    println!("Bias:     {}", evaluate_ratings(&bias, &train, &test)?);
    println!("BiasedMF: {}", evaluate_ratings(&mf, &train, &test)?);
    // ANCHOR_END: evaluate
    Ok(())
}
