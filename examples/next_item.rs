//! `NextItem`: what people choose next, from the items they chose just before.
//! Run with `cargo run --example next_item`.

use recommend::{EASE, Fit, Interactions, NextItem, Recommend, Result, evaluate_next};

fn main() -> Result<()> {
    // ANCHOR: fit
    // Oldest first. People watch a series in order.
    let data = Interactions::implicit([
        ("ana", "alien"),
        ("ana", "aliens"),
        ("ana", "alien 3"),
        ("ben", "alien"),
        ("ben", "aliens"),
        ("ben", "alien 3"),
        ("cleo", "alien 3"),
        ("cleo", "alien"),
        ("dan", "aliens"),
        ("dan", "alien 3"),
    ]);
    let model = NextItem::new().with_l2(0.1).fit(&data)?;
    // Someone who has just watched Aliens.
    let next = model.recommend(&["alien", "aliens"], 1);
    // ANCHOR_END: fit
    assert_eq!(*next[0].item, "alien 3");

    // ANCHOR: evaluate
    // Six films watched round in a circle, each person three in a row: after 1 and 2 comes 3.
    // Without order, 0 goes with 1 and 2 as often as 3 does.
    let rows = (0..12_u32).flat_map(|user| (0..3).map(move |step| (user, (user + step) % 6)));
    let (train, test) = Interactions::implicit(rows).split_last(1);
    let next_item = NextItem::new().with_l2(0.1).fit(&train)?;
    let ease = EASE::new().with_l2(0.1).fit(&train)?;
    let next_item = evaluate_next(&next_item, &train, &test, 1)?;
    let ease = evaluate_next(&ease, &train, &test, 1)?;
    println!("NextItem: {next_item}");
    println!("EASE:     {ease}");
    // ANCHOR_END: evaluate
    assert_eq!((next_item.hit_rate, ease.hit_rate), (1.0, 0.5));
    Ok(())
}
