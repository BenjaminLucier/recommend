//! What `NextItem` learns and recommends.

use recommend::{
    Fit, FittedNextItem, Interactions, NextItem, Recommend, RecommendError, Recommendation,
};

/// Four histories, oldest first.
fn data() -> Interactions<u32, char> {
    let histories = [(1, "abc"), (2, "ab"), (3, "bcd"), (4, "cad")];
    let rows = histories.map(|(user, items)| items.chars().map(move |item| (user, item)));
    Interactions::implicit(rows.into_iter().flatten())
}

fn config() -> NextItem {
    NextItem::new().with_l2(0.5).with_decay(2.0)
}

fn fitted() -> FittedNextItem<char> {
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
fn scores_match_numpy() {
    // From `reference/next_item.py`, which builds every example.
    let model = fitted();
    let after_a = [('b', 0.547_029), ('d', 0.167_846), ('c', 0.070_400)];
    assert_ranked(&model.recommend(&['a'], 10), &after_a);
    assert_ranked(
        &model.recommend(&['a', 'b'], 10),
        &[('c', 0.760_442), ('d', 0.169_876)],
    );
    assert_ranked(&model.recommend(&['d', 'b', 'a'], 10), &[('c', 0.505_733)]);
}

#[test]
fn order_matters() {
    let model = fitted();
    assert_ne!(
        model.recommend(&['a', 'b'], 10),
        model.recommend(&['b', 'a'], 10)
    );
}

#[test]
fn unknown_items_change_nothing_and_a_repeat_counts_where_it_last_is() {
    let model = fitted();
    assert_eq!(
        model.recommend(&['z', 'a', 'z', 'b'], 10),
        model.recommend(&['a', 'b'], 10)
    );
    assert_eq!(
        model.recommend(&['a', 'b', 'a'], 10),
        model.recommend(&['b', 'a'], 10)
    );
    assert_ranked(&model.recommend(&[], 10), &[]);
    assert_ranked(&model.recommend(&['z'], 10), &[]);
}

#[test]
fn only_recent_items_count() {
    // With a decay of 0.2, only the last item counts.
    let model = config().with_decay(0.2).fit(&data()).unwrap();
    let scores = |history: &[char]| {
        let list = model.rank(history).filter(|r| *r.item != 'd');
        list.map(|r| (*r.item, r.score.to_bits()))
            .collect::<Vec<_>>()
    };
    // The history's own items are never recommended, so `d` is left out of both.
    assert_eq!(scores(&['d', 'a']), scores(&['a']));
}

#[test]
fn bad_settings_too_many_items_and_empty_data_are_refused() {
    let bad = [
        (config().with_l2(0.0), "l2"),
        (config().with_l2(f64::NAN), "l2"),
        (config().with_decay(0.0), "decay"),
        (config().with_decay(f64::INFINITY), "decay"),
    ];
    for (config, setting) in bad {
        match config.fit(&data()) {
            Err(RecommendError::InvalidParameter { name, .. }) => assert_eq!(name, setting),
            other => panic!("{config:?} gave {other:?}"),
        }
    }
    let result = config().with_max_items(3).fit(&data());
    assert!(matches!(
        result,
        Err(RecommendError::TooManyItems {
            n_items: 4,
            max_items: 3
        })
    ));
    let empty = Interactions::implicit(Vec::<(u32, char)>::new());
    assert!(matches!(
        config().fit(&empty),
        Err(RecommendError::EmptyInput)
    ));
}
