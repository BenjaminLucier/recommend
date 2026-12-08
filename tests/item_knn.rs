//! What `ItemKNN` finds similar and recommends.

use recommend::{
    Fit, FittedItemKNN, Interactions, ItemKNN, Recommend, RecommendError, Recommendation,
};

/// a has 4 users, b 3 and c 2. Shared: a and b 2, a and c 1, b and c 1. So the similarities are
/// ab = 2 / sqrt(12) = 0.577350, ac = 1 / sqrt(8) = 0.353553, bc = 1 / sqrt(6) = 0.408248.
fn fitted(n_neighbors: usize) -> FittedItemKNN<char> {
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
    let config = ItemKNN::new().with_n_neighbors(n_neighbors);
    config.fit(&data).unwrap()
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
fn similarity_is_the_cosine_of_the_items_users() {
    let model = fitted(20);
    let similar = model.similar_items(&'a', 10).unwrap();
    assert_ranked(&similar, &[('b', 0.577_350), ('c', 0.353_553)]);
    let similar = model.similar_items(&'c', 1).unwrap();
    assert_ranked(&similar, &[('b', 0.408_248)]);
    assert!(model.similar_items(&'z', 10).is_none());
}

#[test]
fn a_score_is_the_sum_of_similarities_to_the_history() {
    let model = fitted(20);
    assert_ranked(&model.recommend(&['a', 'b'], 10), &[('c', 0.761_801)]);
    let top = model.recommend(&['c'], 10);
    assert_ranked(&top, &[('b', 0.408_248), ('a', 0.353_553)]);
    assert_ranked(&model.recommend(&['c'], 1), &[('b', 0.408_248)]);
}

#[test]
fn repeated_and_unknown_items_in_the_history_change_nothing() {
    let top = fitted(20);
    let top = top.recommend(&['a', 'z', 'b', 'a'], 10);
    assert_ranked(&top, &[('c', 0.761_801)]);
}

#[test]
fn only_the_nearest_neighbors_are_reached() {
    // With one neighbour each, a and b have only each other.
    let model = fitted(1);
    assert_ranked(&model.recommend(&['a', 'b'], 10), &[]);
    assert_ranked(&model.recommend(&['c'], 10), &[('b', 0.408_248)]);
}

#[test]
fn an_empty_history_gets_nothing() {
    assert_ranked(&fitted(20).recommend(&[], 10), &[]);
}

#[test]
fn ties_go_to_the_item_that_appeared_first() {
    let data = Interactions::implicit([(1, 'd'), (1, 'b'), (1, 'c'), (1, 'a')]);
    let model = ItemKNN::new().with_n_neighbors(2).fit(&data).unwrap();
    assert_ranked(&model.recommend(&['a'], 10), &[('d', 1.0), ('b', 1.0)]);
}

#[test]
fn bad_settings_and_empty_data_are_refused() {
    let data = Interactions::implicit([(1, 'a')]);
    let result = ItemKNN::new().with_n_neighbors(0).fit(&data);
    assert!(matches!(
        result,
        Err(RecommendError::InvalidParameter {
            name: "n_neighbors",
            ..
        })
    ));
    let empty = Interactions::implicit(Vec::<(u32, char)>::new());
    let result = ItemKNN::new().fit(&empty);
    assert!(matches!(result, Err(RecommendError::EmptyInput)));
}
