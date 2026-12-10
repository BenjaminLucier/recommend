//! Item neighbours: `ItemKNN`'s cosine similarity, and how `RP3beta` holds back popular items.
//! Run with `cargo run --example neighbours`.

use recommend::{Fit, Interactions, ItemKNN, RP3beta, Recommend, Recommendation, Result};

fn items(list: &[Recommendation<'_, &'static str>]) -> String {
    let names: Vec<_> = list
        .iter()
        .map(|r| format!("{} {:.3}", r.item, r.score))
        .collect();
    names.join(", ")
}

fn main() -> Result<()> {
    // ANCHOR: data
    // Everyone has seen Titanic. Two of the three who saw Solaris also saw Stalker.
    let data = Interactions::implicit([
        ("ana", "titanic"),
        ("ana", "solaris"),
        ("ana", "stalker"),
        ("ben", "titanic"),
        ("ben", "solaris"),
        ("ben", "stalker"),
        ("cleo", "titanic"),
        ("cleo", "solaris"),
        ("dan", "titanic"),
        ("eve", "titanic"),
        ("fay", "titanic"),
    ]);
    // ANCHOR_END: data

    // ANCHOR: item_knn
    let knn = ItemKNN::new().fit(&data)?;
    let like_solaris = knn.recommend(&["solaris"], 2);
    println!("ItemKNN: {}", items(&like_solaris));
    // ANCHOR_END: item_knn
    assert_eq!(*like_solaris[0].item, "stalker");
    // 2 shared / sqrt(3 × 2) and 3 shared / sqrt(3 × 6).
    assert!((like_solaris[0].score - 2.0 / 6f64.sqrt()).abs() < 1e-12);
    assert!((like_solaris[1].score - 3.0 / 18f64.sqrt()).abs() < 1e-12);

    // ANCHOR: rp3beta
    for beta in [0.0, 0.5, 1.0] {
        let walk = RP3beta::new().with_beta(beta).fit(&data)?;
        println!(
            "RP3beta, beta {beta}: {}",
            items(&walk.recommend(&["solaris"], 2))
        );
    }
    // ANCHOR_END: rp3beta
    let first = |beta| -> Result<&str> {
        let walk = RP3beta::new().with_beta(beta).fit(&data)?;
        Ok(walk.recommend(&["solaris"], 1)[0].item)
    };
    assert_eq!((first(0.0)?, first(1.0)?), ("titanic", "stalker"));
    Ok(())
}
