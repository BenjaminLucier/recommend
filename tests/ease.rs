//! What `EASE` learns and recommends.

use recommend::{EASE, Fit, FittedEASE, Interactions, Recommend, RecommendError, Recommendation};

/// The same data as `ItemKNN`'s tests, fitted with an `l2` of 1.
fn fitted() -> FittedEASE<char> {
    let data = Interactions::implicit([
        (1, 'a'),
        (1, 'b'),
        (2, 'b'),
        (2, 'a'),
        (3, 'a'),
        (3, 'c'),
        (4, 'a'),
        (5, 'b'),
        (5, 'c'),
    ]);
    EASE::new().with_l2(1.0).fit(&data).unwrap()
}

#[track_caller]
fn assert_ranked(actual: &[Recommendation<'_, char>], expected: &[(char, f64)]) {
    let same = actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, e)| *a.item == e.0 && (a.score - e.1).abs() < 1e-6);
    assert!(same, "{actual:?} != {expected:?}");
}

#[test]
fn scores_match_numpy() {
    // P = inv(XᵀX + I), then -P / diag(P).
    let model = fitted();
    assert_ranked(
        &model.recommend(&['a'], 10),
        &[('b', 0.357_143), ('c', 0.125)],
    );
    assert_ranked(
        &model.recommend(&['c'], 10),
        &[('b', 0.214_286), ('a', 0.181_818)],
    );
    assert_ranked(&model.recommend(&['a', 'b'], 10), &[('c', 0.3125)]);
    assert_ranked(&model.recommend(&['c'], 1), &[('b', 0.214_286)]);
}

#[test]
fn repeated_and_unknown_items_in_the_history_change_nothing() {
    let model = fitted();
    let top = model.recommend(&['a', 'z', 'b', 'a'], 10);
    assert_ranked(&top, &[('c', 0.3125)]);
}

#[test]
fn an_item_the_history_speaks_against_is_not_recommended() {
    // a and c both go with b, and never with each other.
    let data = Interactions::implicit([(1, 'a'), (1, 'b'), (2, 'b'), (2, 'c')]);
    let model = EASE::new().with_l2(1.0).fit(&data).unwrap();
    let top = model.recommend(&['a'], 10);
    assert_eq!(top.iter().map(|r| *r.item).collect::<Vec<_>>(), ['b']);
}

#[test]
fn a_history_with_nothing_known_gets_nothing() {
    let model = fitted();
    assert_ranked(&model.recommend(&[], 10), &[]);
    assert_ranked(&model.recommend(&['z'], 10), &[]);
}

#[test]
fn ties_go_to_the_item_that_appeared_first() {
    let data = Interactions::implicit([(1, 'd'), (2, 'b'), (1, 'a'), (2, 'a')]);
    let model = EASE::new().with_l2(1.0).fit(&data).unwrap();
    let top = model.recommend(&['a'], 10);
    assert_eq!(top[0].score.to_bits(), top[1].score.to_bits());
    assert_eq!((top[0].item, top[1].item), (&'d', &'b'));
}

#[test]
fn bad_settings_and_empty_data_are_refused() {
    let data = Interactions::implicit([(1, 'a'), (1, 'b')]);
    // 1e-300 vanishes next to the counts, and a and b have the same users.
    for l2 in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-300] {
        let result = EASE::new().with_l2(l2).fit(&data);
        assert!(
            matches!(
                result,
                Err(RecommendError::InvalidParameter { name: "l2", .. })
            ),
            "{l2}"
        );
    }
    let empty = Interactions::implicit(Vec::<(u32, char)>::new());
    let result = EASE::new().fit(&empty);
    assert!(matches!(result, Err(RecommendError::EmptyInput)));
}

#[test]
fn a_catalogue_above_max_items_is_refused() {
    let data = Interactions::implicit([(1, 'a'), (1, 'b')]);
    assert!(EASE::new().with_max_items(2).fit(&data).is_ok());
    let result = EASE::new().with_max_items(1).fit(&data);
    assert!(matches!(
        result,
        Err(RecommendError::TooManyItems {
            n_items: 2,
            max_items: 1
        })
    ));
}
