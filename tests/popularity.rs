//! What `Popularity` recommends.

use recommend::{Fit, Interactions, Popularity, Recommend, RecommendError};

/// c has 3 users, a and d have 2 (a appears first), b has 1.
fn fitted() -> impl Recommend<char> {
    let data = Interactions::implicit([
        (1, 'a'),
        (1, 'b'),
        (1, 'c'),
        (2, 'd'),
        (2, 'c'),
        (2, 'a'),
        (3, 'c'),
        (3, 'd'),
        // A repeat: still one user.
        (1, 'b'),
        (1, 'b'),
    ]);
    Popularity::new().fit(&data).unwrap()
}

fn ranked(model: &impl Recommend<char>, history: &[char], k: usize) -> Vec<(char, f64)> {
    let top = model.recommend(history, k);
    top.iter().map(|r| (*r.item, r.score)).collect()
}

#[test]
fn items_are_ranked_by_how_many_users_they_have() {
    let expected = [('c', 3.0), ('a', 2.0), ('d', 2.0), ('b', 1.0)];
    assert_eq!(ranked(&fitted(), &[], 10), expected);
}

#[test]
fn items_in_the_history_are_replaced_by_the_next_best() {
    assert_eq!(ranked(&fitted(), &['c', 'd'], 2), [('a', 2.0), ('b', 1.0)]);
}

#[test]
fn unknown_items_in_the_history_are_ignored() {
    assert_eq!(ranked(&fitted(), &['z'], 1), [('c', 3.0)]);
}

#[test]
fn someone_who_has_everything_gets_nothing() {
    assert_eq!(ranked(&fitted(), &['a', 'b', 'c', 'd'], 5), []);
}

#[test]
fn fitting_on_no_interactions_is_refused() {
    let data = Interactions::implicit(Vec::<(u32, char)>::new());
    let result = Popularity::new().fit(&data);
    assert!(matches!(result, Err(RecommendError::EmptyInput)));
}
