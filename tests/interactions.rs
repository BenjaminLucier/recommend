//! What goes into `Interactions` and what comes back out.

use recommend::{Interactions, RecommendError};

#[test]
fn each_users_items_keep_their_order_when_users_are_mixed() {
    let plays = Interactions::implicit([
        ("ben", "dune"),
        ("ana", "heat"),
        ("ben", "alien"),
        ("ana", "dune"),
    ]);
    assert!(plays.history("ana").unwrap().eq(&["heat", "dune"]));
    assert!(plays.history("ben").unwrap().eq(&["dune", "alien"]));
    assert_eq!(plays.users(), ["ben", "ana"]);
    assert_eq!(plays.items(), ["dune", "heat", "alien"]);
}

#[test]
fn a_repeated_pair_counts_once_where_it_first_appears_and_weighs_more() {
    let plays = Interactions::implicit([(1, 'a'), (2, 'a'), (1, 'b'), (1, 'a'), (2, 'a')]);
    assert_eq!(plays.n_interactions(), 3);
    assert!(plays.history(&1).unwrap().eq(&['a', 'b']));
    assert!(plays.history(&2).unwrap().eq(&['a']));
    assert!(plays.weights(&1).unwrap().eq([(&'a', 2.0), (&'b', 1.0)]));
    assert!(plays.weights(&2).unwrap().eq([(&'a', 2.0)]));
}

#[test]
fn weights_add_up_for_repeats() {
    let plays = Interactions::weighted([(1, 'a', 2.5), (1, 'b', 1.0), (1, 'a', 0.5)]).unwrap();
    assert!(plays.weights(&1).unwrap().eq([(&'a', 3.0), (&'b', 1.0)]));
    assert_eq!(plays.n_interactions(), 2);
}

#[test]
fn weights_that_are_not_finite_or_above_zero_are_refused_at_the_first() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let rows = [(1, 'a', 1.0), (1, 'b', bad), (2, 'a', -2.0)];
        match Interactions::weighted(rows) {
            Err(RecommendError::InvalidWeight { row: 1, value }) => {
                assert_eq!(value.to_bits(), bad.to_bits());
            }
            other => panic!("{bad} gave {other:?}"),
        }
    }
}

#[test]
fn owned_ids_are_looked_up_by_reference() {
    let plays = Interactions::implicit([(String::from("ana"), 7)]);
    assert!(plays.history("ana").unwrap().eq(&[7]));
    assert!(plays.history("ben").is_none());
}

#[test]
fn no_rows_is_allowed() {
    let plays = Interactions::implicit(Vec::<(u32, u32)>::new());
    assert_eq!(
        (plays.n_users(), plays.n_items(), plays.n_interactions()),
        (0, 0, 0)
    );
    assert!(plays.history(&1).is_none());
}

#[test]
fn ratings_stay_with_their_items() {
    let ratings = Interactions::explicit([(1, 'a', 5.0), (2, 'a', 0.0), (1, 'b', -1.5)]).unwrap();
    assert!(ratings.ratings(&1).unwrap().eq([(&'a', 5.0), (&'b', -1.5)]));
    assert!(ratings.ratings(&2).unwrap().eq([(&'a', 0.0)]));
    assert!(ratings.ratings(&3).is_none());
}

#[test]
fn the_first_non_finite_rating_is_refused() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let result = Interactions::explicit([(1, 'a', 5.0), (1, 'b', bad), (1, 'c', f64::NAN)]);
        assert!(
            matches!(result, Err(RecommendError::NonFiniteRating { row: 1, .. })),
            "{bad}"
        );
    }
}

#[test]
fn rating_an_item_twice_is_refused_at_the_earliest_repeat() {
    // User 1's repeat is at row 4, but user 2's comes first, at row 3.
    let result = Interactions::explicit([
        (1, 'a', 5.0),
        (2, 'a', 4.0),
        (2, 'b', 4.0),
        (2, 'a', 4.0),
        (1, 'a', 1.0),
    ]);
    assert!(matches!(
        result,
        Err(RecommendError::DuplicateRating {
            row: 3,
            first_row: 1
        })
    ));
}

#[test]
fn split_last_takes_each_users_last_items_and_leaves_them_one() {
    let plays =
        Interactions::implicit([(1, 'a'), (2, 'b'), (1, 'b'), (1, 'c'), (2, 'd'), (3, 'e')]);
    let (older, last) = plays.split_last(2);
    assert!(older.history(&1).unwrap().eq(&['a']));
    assert!(last.history(&1).unwrap().eq(&['b', 'c']));
    // 2 has only two, so keeps the first; 3 has one, so isn't tested.
    assert!(older.history(&2).unwrap().eq(&['b']));
    assert!(last.history(&2).unwrap().eq(&['d']));
    assert!(older.history(&3).unwrap().eq(&['e']));
    assert!(last.history(&3).is_none());
    // Users and items keep their order, and each part has only its own.
    assert_eq!(older.users(), [1, 2, 3]);
    assert_eq!(older.items(), ['a', 'b', 'e']);
    assert_eq!(last.users(), [1, 2]);
    assert_eq!(last.items(), ['b', 'c', 'd']);
}

#[test]
fn split_last_keeps_ratings_and_takes_nothing_for_zero() {
    let ratings = Interactions::explicit([(1, 'a', 4.0), (1, 'b', 2.0), (2, 'a', 5.0)]).unwrap();
    let (older, last) = ratings.split_last(1);
    assert!(older.ratings(&1).unwrap().eq([(&'a', 4.0)]));
    assert!(last.ratings(&1).unwrap().eq([(&'b', 2.0)]));
    assert!(older.ratings(&2).unwrap().eq([(&'a', 5.0)]));

    let (all, none) = ratings.split_last(0);
    assert_eq!(all.n_interactions(), 3);
    assert_eq!((none.n_users(), none.n_items()), (0, 0));
}
