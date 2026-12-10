//! What `ALS` learns and recommends.

use recommend::{ALS, Fit, FittedALS, Interactions, Recommend, RecommendError, Recommendation};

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

fn config() -> ALS {
    let config = ALS::new().with_n_factors(2).with_n_iterations(3);
    config.with_l2(0.1).with_unobserved_weight(0.5)
}

fn fitted() -> FittedALS<char> {
    config().fit(&data()).unwrap()
}

#[track_caller]
fn assert_ranked(actual: &[Recommendation<'_, char>], expected: &[(char, f64)]) {
    let same = actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, e)| *a.item == e.0 && (a.score - e.1).abs() < 1e-5);
    assert!(same, "{actual:?} != {expected:?}");
}

#[test]
fn scores_match_numpy() {
    // From `reference/als.py`, which starts from the same random numbers.
    let model = fitted();
    assert_ranked(
        &model.recommend(&['a'], 10),
        &[('b', 0.279_390), ('c', 0.012_063)],
    );
    assert_ranked(
        &model.recommend(&['c'], 10),
        &[('b', 0.250_967), ('a', 0.012_624)],
    );
    assert_ranked(&model.recommend(&['a', 'b'], 10), &[('c', 0.236_368)]);
    assert_ranked(&model.recommend(&['c'], 1), &[('b', 0.250_967)]);
}

#[test]
fn weighted_scores_match_numpy() {
    let weighted = Interactions::weighted([
        (1, 'a', 4.0),
        (1, 'b', 1.0),
        (2, 'b', 9.0),
        (2, 'a', 1.0),
        (3, 'a', 1.0),
        (3, 'c', 4.0),
        (4, 'a', 1.0),
        (5, 'b', 1.0),
        (5, 'c', 1.0),
    ])
    .unwrap();
    // From `reference/als.py`, with each choice counting as the square root of its weight.
    let model = config().with_weight_power(0.5).fit(&weighted).unwrap();
    assert_ranked(
        &model.recommend(&['a'], 10),
        &[('b', 0.406_966), ('c', 0.063_082)],
    );
    assert_ranked(
        &model.recommend(&['c'], 10),
        &[('b', 0.089_110), ('a', 0.053_223)],
    );
    assert_ranked(&model.recommend(&['a', 'b'], 10), &[('c', 0.135_611)]);
}

#[test]
fn weights_are_ignored_at_a_power_of_zero() {
    let pairs = [(1, 'a'), (1, 'b'), (2, 'b'), (2, 'a'), (3, 'a'), (3, 'c')];
    let pairs = pairs.into_iter().chain([(4, 'a'), (5, 'b'), (5, 'c')]);
    let heavy = pairs.map(|(user, item)| (user, item, f64::from(user) * 3.0));
    let heavy = Interactions::weighted(heavy).unwrap();
    let model = config().with_weight_power(0.0).fit(&heavy).unwrap();
    let unweighted = fitted();
    for history in [&['a'][..], &['c'], &['a', 'b']] {
        assert_eq!(
            model.recommend(history, 10),
            unweighted.recommend(history, 10)
        );
    }
}

#[test]
fn repeated_and_unknown_items_in_the_history_change_nothing() {
    let model = fitted();
    assert_eq!(
        model.recommend(&['a', 'z', 'b', 'a'], 10),
        model.recommend(&['a', 'b'], 10)
    );
}

#[test]
fn a_history_with_nothing_known_gets_nothing() {
    let model = fitted();
    assert_ranked(&model.recommend(&[], 10), &[]);
    assert_ranked(&model.recommend(&['z'], 10), &[]);
}

#[test]
fn the_seed_decides_the_model() {
    let scores = |config: ALS| {
        config.fit(&data()).unwrap().recommend(&['a'], 1)[0]
            .score
            .to_bits()
    };
    let config = config().with_n_iterations(1);
    assert_eq!(scores(config.clone()), scores(config.clone().with_seed(0)));
    assert_ne!(scores(config.clone()), scores(config.with_seed(1)));
}

#[test]
fn bad_settings_and_empty_data_are_refused() {
    let bad = [
        (config().with_n_factors(0), "n_factors"),
        (config().with_n_iterations(0), "n_iterations"),
        (config().with_l2(0.0), "l2"),
        (config().with_l2(f64::NAN), "l2"),
        (config().with_l2(f64::INFINITY), "l2"),
        // More factors than items, and next to nothing to settle the rest.
        (config().with_n_factors(8).with_l2(1e-300), "l2"),
        (config().with_unobserved_weight(0.0), "unobserved_weight"),
        (config().with_unobserved_weight(1.1), "unobserved_weight"),
        (
            config().with_unobserved_weight(f64::NAN),
            "unobserved_weight",
        ),
        (config().with_weight_power(-0.5), "weight_power"),
        (config().with_weight_power(f64::NAN), "weight_power"),
    ];
    for (config, setting) in bad {
        match config.fit(&data()) {
            Err(RecommendError::InvalidParameter { name, .. }) => assert_eq!(name, setting),
            other => panic!("{config:?} gave {other:?}"),
        }
    }
    let empty = Interactions::implicit(Vec::<(u32, char)>::new());
    assert!(matches!(
        config().fit(&empty),
        Err(RecommendError::EmptyInput)
    ));
}

/// What `a`, `b` and `c` are, and two new items like them.
fn tags() -> Vec<(char, Vec<&'static str>)> {
    vec![
        ('a', vec!["x", "y"]),
        ('b', vec!["x"]),
        ('c', vec!["y"]),
        ('d', vec!["x"]),
        ('e', vec!["y"]),
    ]
}

#[test]
fn new_items_match_numpy() {
    // From `reference/als.py`.
    let model = fitted().with_new_items(tags()).unwrap();
    let for_a = [
        ('b', 0.260_117),
        ('d', 0.090_484),
        ('e', 0.068_940),
        ('c', 0.023_133),
    ];
    assert_ranked(&model.recommend(&['a'], 10), &for_a);
    // A new item counts in a history too.
    let for_d = [
        ('a', 0.149_934),
        ('b', 0.136_768),
        ('c', 0.088_515),
        ('e', 0.038_121),
    ];
    assert_ranked(&model.recommend(&['d'], 10), &for_d);
}

#[test]
fn new_items_need_a_tag_the_model_has_learned() {
    let mut more = tags();
    more.extend([('f', vec![]), ('g', vec!["z"])]);
    let model = fitted().with_new_items(more).unwrap();
    let expected = fitted().with_new_items(tags()).unwrap();
    assert_eq!(model.recommend(&['a'], 10), expected.recommend(&['a'], 10));
    assert_ranked(&model.recommend(&['f', 'g'], 10), &[]);

    for useless in [vec![], vec![('a', vec![])], vec![('d', vec!["x"])]] {
        let result = fitted().with_new_items(useless);
        let refused = matches!(
            result,
            Err(RecommendError::InvalidParameter { name: "tags", .. })
        );
        assert!(refused, "{result:?}");
    }
}

#[test]
fn tags_can_come_one_by_one_and_repeats_count_once() {
    let one_by_one = [
        ('a', ["x"]),
        ('b', ["x"]),
        ('c', ["y"]),
        ('d', ["x"]),
        ('e', ["y"]),
        ('d', ["x"]),
        ('a', ["y"]),
        ('a', ["x"]),
    ];
    let model = fitted().with_new_items(one_by_one).unwrap();
    let expected = fitted().with_new_items(tags()).unwrap();
    let expected = expected.recommend(&['a'], 10);
    let expected: Vec<(char, f64)> = expected.iter().map(|r| (*r.item, r.score)).collect();
    assert_ranked(&model.recommend(&['a'], 10), &expected);
}

#[test]
fn rankings_of_big_catalogues_give_the_same_as_scoring_every_item_and_sorting() {
    // 2,000 users with overlapping tastes over 12,000 items: enough items that a ranking scores
    // the ones with the longest factors first.
    let pairs = (0..2_000_u32)
        .flat_map(|user| (0..12_u32).map(move |step| (user, (user * 6 + step * 17) % 12_000)));
    let data = Interactions::implicit(pairs);
    assert!(data.n_items() >= 10_000);
    let model = ALS::new().with_n_factors(16).fit(&data).unwrap();
    let items: Vec<u32> = data.items().to_vec();
    for user in [0_u32, 17, 999, 1_999] {
        let history: Vec<u32> = data.history(&user).unwrap().copied().collect();
        let ranked: Vec<(u32, f64)> = model.rank(&history).map(|r| (*r.item, r.score)).collect();
        let mut sorted: Vec<(usize, u32, f64)> = (items.iter().enumerate())
            .zip(model.score(&history, &items))
            .filter_map(|((number, &item), score)| Some((number, item, score?)))
            .collect();
        sorted.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
        let sorted: Vec<(u32, f64)> = sorted.into_iter().map(|(_, item, s)| (item, s)).collect();
        assert_ne!(ranked, []);
        assert_eq!(ranked, sorted);
    }
}
