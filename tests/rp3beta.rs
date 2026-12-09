//! What `RP3beta` learns and recommends.

use recommend::{
    Fit, FittedRP3beta, Interactions, ItemKNN, RP3beta, Recommend, RecommendError, Recommendation,
};

/// The same data as `ItemKNN`'s tests.
fn data() -> Interactions<u32, char> {
    Interactions::implicit([
        (1, 'a'),
        (1, 'b'),
        (2, 'b'),
        (2, 'a'),
        (3, 'a'),
        (3, 'c'),
        (4, 'a'),
        (5, 'b'),
        (5, 'c'),
    ])
}

/// An `alpha` of 1, so each step's chance counts as it is.
fn config() -> RP3beta {
    RP3beta::new().with_alpha(1.0)
}

fn fitted() -> FittedRP3beta<char> {
    config().fit(&data()).unwrap()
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
fn scores_match_scipy() {
    // From `reference/rp3beta.py`. a's users chose 2, 2, 2 and 1 items, so from a the walk reaches
    // b with a chance of 1/4 × (1/2 + 1/2), held back by b's 3 users to the power 0.5.
    let model = fitted();
    assert_ranked(
        &model.recommend(&['a'], 10),
        &[('b', 0.144_338), ('c', 0.088_388)],
    );
    assert_ranked(
        &model.recommend(&['c'], 10),
        &[('b', 0.144_338), ('a', 0.125)],
    );
    assert_ranked(&model.recommend(&['a', 'b'], 10), &[('c', 0.206_239)]);
    assert_ranked(
        &model.similar_items(&'a', 10).unwrap(),
        &[('b', 0.144_338), ('c', 0.088_388)],
    );
}

#[test]
fn without_beta_popular_items_win() {
    let model = config().with_beta(0.0).fit(&data()).unwrap();
    // From c the walk is as likely to reach a as b, and a is the more popular.
    assert_ranked(&model.recommend(&['c'], 10), &[('a', 0.25), ('b', 0.25)]);
    let model = config().with_beta(2.0).fit(&data()).unwrap();
    assert_eq!(*model.recommend(&['c'], 1)[0].item, 'b');
}

#[test]
fn it_ranks_as_item_knn_would_with_alpha_and_beta_at_zero() {
    let model = RP3beta::new()
        .with_alpha(0.0)
        .with_beta(0.0)
        .fit(&data())
        .unwrap();
    // Each shared user counts 1, as in the cosine's numerator.
    assert_ranked(&model.recommend(&['a'], 10), &[('b', 2.0), ('c', 1.0)]);
    let knn = ItemKNN::new().fit(&data()).unwrap();
    let items = |r: Vec<Recommendation<'_, char>>| r.iter().map(|r| *r.item).collect::<Vec<_>>();
    assert_eq!(
        items(model.recommend(&['b'], 10)),
        items(knn.recommend(&['b'], 10))
    );
}

#[test]
fn repeated_and_unknown_items_in_the_history_change_nothing() {
    let model = fitted();
    assert_eq!(
        model.recommend(&['a', 'z', 'b', 'a'], 10),
        model.recommend(&['a', 'b'], 10)
    );
    assert_ranked(&model.recommend(&['z'], 10), &[]);
}

#[test]
fn only_the_nearest_neighbors_are_reached() {
    let model = config().with_n_neighbors(1).fit(&data()).unwrap();
    assert_ranked(&model.recommend(&['a'], 10), &[('b', 0.144_338)]);
}

#[test]
fn bad_settings_and_empty_data_are_refused() {
    let data = Interactions::implicit([(1, 'a')]);
    let bad = [
        (RP3beta::new().with_n_neighbors(0), "n_neighbors"),
        (RP3beta::new().with_alpha(-1.0), "alpha"),
        (RP3beta::new().with_alpha(f64::NAN), "alpha"),
        (RP3beta::new().with_beta(-0.5), "beta"),
        (RP3beta::new().with_beta(f64::INFINITY), "beta"),
    ];
    for (config, setting) in bad {
        match config.fit(&data) {
            Err(RecommendError::InvalidParameter { name, .. }) => assert_eq!(name, setting),
            other => panic!("{config:?} gave {other:?}"),
        }
    }
    let empty = Interactions::implicit(Vec::<(u32, char)>::new());
    let result = RP3beta::new().fit(&empty);
    assert!(matches!(result, Err(RecommendError::EmptyInput)));
}
