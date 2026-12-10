//! Building interactions: what people did, how much, and what they said.
//! Run with `cargo run --example interactions`.

use recommend::{Interactions, RecommendError, Result};

fn main() -> Result<()> {
    // ANCHOR: implicit
    // Clicks, plays or purchases, oldest first.
    let plays = Interactions::implicit([
        ("ana", "dune"),
        ("ana", "heat"),
        ("ben", "dune"),
        ("ana", "dune"), // A repeat: still one interaction, now with a weight of 2.
    ]);
    assert_eq!(
        (plays.n_users(), plays.n_items(), plays.n_interactions()),
        (2, 2, 3)
    );
    assert!(plays.history("ana").unwrap().eq(&["dune", "heat"]));
    assert!(
        plays
            .weights("ana")
            .unwrap()
            .eq([(&"dune", 2.0), (&"heat", 1.0)])
    );
    assert!(plays.history("zoe").is_none()); // Unknown, which isn't the same as empty.
    // ANCHOR_END: implicit

    // ANCHOR: weighted
    // How much: minutes listened, here.
    let listens = Interactions::weighted([("ana", "song 1", 31.5), ("ana", "song 2", 2.0)])?;
    assert!(
        listens
            .weights("ana")
            .unwrap()
            .eq([(&"song 1", 31.5), (&"song 2", 2.0)])
    );

    let broken = Interactions::weighted([("ana", "song 1", 1.0), ("ben", "song 1", f64::NAN)]);
    assert!(matches!(
        broken,
        Err(RecommendError::InvalidWeight { row: 1, .. })
    ));
    // ANCHOR_END: weighted

    // ANCHOR: explicit
    // What people said: ratings.
    let ratings = Interactions::explicit([("ana", "dune", 5.0), ("ana", "heat", 3.0)])?;
    assert!(
        ratings
            .ratings("ana")
            .unwrap()
            .eq([(&"dune", 5.0), (&"heat", 3.0)])
    );

    let twice = Interactions::explicit([("ana", "dune", 5.0), ("ana", "dune", 4.0)]);
    assert_eq!(
        twice.unwrap_err(),
        RecommendError::DuplicateRating {
            row: 1,
            first_row: 0
        }
    );
    // ANCHOR_END: explicit

    // ANCHOR: owned
    // From your own data, such as columns from a dataframe. Numbers are the cheapest ids.
    let users: Vec<u32> = vec![7, 7, 9];
    let items: Vec<u64> = vec![1_001, 1_002, 1_001];
    let data = Interactions::implicit(users.iter().copied().zip(items.iter().copied()));
    assert_eq!(data.users(), &[7, 9]);
    assert_eq!(data.items(), &[1_001, 1_002]);
    // ANCHOR_END: owned

    // ANCHOR: split_last
    let plays = Interactions::implicit([
        ("ana", "alien"),
        ("ana", "aliens"),
        ("ana", "alien 3"),
        ("ben", "alien"),
        ("ben", "aliens"),
        ("cleo", "heat"),
    ]);
    let (train, test) = plays.split_last(1);
    assert!(train.history("ana").unwrap().eq(&["alien", "aliens"]));
    assert!(test.history("ana").unwrap().eq(&["alien 3"]));
    // Cleo has one item, which stays in train, so she isn't tested.
    assert!(test.history("cleo").is_none());
    // ANCHOR_END: split_last

    // ANCHOR: cutoff
    // Rows with a time, oldest first. Everything before the cutoff is the past.
    let rows = [
        (1_700_000_000, "ana", "alien"),
        (1_700_000_100, "ben", "alien"),
        (1_700_500_000, "ana", "aliens"),
        (1_700_600_000, "ben", "aliens"),
    ];
    let cutoff = 1_700_400_000;
    let at = rows.partition_point(|&(time, _, _)| time < cutoff);
    let (past, future) = rows.split_at(at);
    let train = Interactions::implicit(past.iter().map(|&(_, user, item)| (user, item)));
    let test = Interactions::implicit(future.iter().map(|&(_, user, item)| (user, item)));
    // ANCHOR_END: cutoff
    assert_eq!((train.n_interactions(), test.n_interactions()), (2, 2));
    Ok(())
}
