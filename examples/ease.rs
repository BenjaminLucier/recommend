//! `EASE`: item-to-item weights learned all together, and its size limit.
//! Run with `cargo run --example ease`.

use recommend::{EASE, Fit, Interactions, Recommend, RecommendError, Result};

fn main() -> Result<()> {
    // ANCHOR: fit
    let data = Interactions::implicit([
        ("ana", "alien"),
        ("ana", "aliens"),
        ("ben", "alien"),
        ("ben", "aliens"),
        ("cleo", "alien"),
        ("cleo", "heat"),
        ("dan", "heat"),
        ("dan", "ronin"),
    ]);
    // A small l2 for a small dataset: try 100 to 1,000 on real data.
    let model = EASE::new().with_l2(0.5).fit(&data)?;
    for r in model.recommend(&["alien"], 10) {
        println!("{} {:.3}", r.item, r.score);
    }
    // ANCHOR_END: fit
    let list = model.recommend(&["alien"], 10);
    assert_eq!(*list[0].item, "aliens");
    // Ronin's weight from Alien is negative: Alien fans who strayed went to Heat, not Ronin.
    assert!(list.iter().all(|r| *r.item != "ronin"));
    assert!(model.score(&["alien"], &["ronin"])[0].is_none());

    // ANCHOR: limit
    let refused = EASE::new().with_max_items(3).fit(&data);
    assert_eq!(
        refused.unwrap_err(),
        RecommendError::TooManyItems {
            n_items: 4,
            max_items: 3
        }
    );
    // ANCHOR_END: limit
    Ok(())
}
