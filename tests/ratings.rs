//! What the ratings models predict, and how predictions are measured.

use recommend::{
    Bias, BiasedMF, Explicit, Fit, Interactions, Predict, RecommendError, evaluate_ratings,
};

/// The mean is 32 / 9.
fn data() -> Interactions<u32, char, Explicit> {
    let ratings = [
        (0, 'a', 5.0),
        (0, 'b', 4.0),
        (1, 'a', 4.0),
        (1, 'c', 1.0),
        (2, 'b', 5.0),
        (2, 'c', 2.0),
        (3, 'a', 2.0),
        (3, 'c', 5.0),
        (3, 'd', 4.0),
    ];
    Interactions::explicit(ratings).unwrap()
}

fn mf() -> BiasedMF {
    let config = BiasedMF::new().with_n_factors(2).with_n_iterations(3);
    config.with_l2(0.001)
}

fn models() -> [(&'static str, Box<dyn Predict<char> + Sync>); 2] {
    let bias = Bias::new().with_l2(1.0).fit(&data()).unwrap();
    let mf = mf().fit(&data()).unwrap();
    [("Bias", Box::new(bias)), ("BiasedMF", Box::new(mf))]
}

#[track_caller]
fn assert_close(actual: &[f64], expected: &[f64]) {
    let close = |(a, e): (&f64, &f64)| (a - e).abs() < 1e-6;
    let same = actual.len() == expected.len() && actual.iter().zip(expected).all(close);
    assert!(same, "{actual:?} != {expected:?}");
}

#[test]
fn bias_matches_numpy() {
    let model = Bias::new().with_l2(1.0).fit(&data()).unwrap();
    // The last item is unknown, so only the person's bias counts.
    let items = ['a', 'b', 'c', 'd', 'z'];
    let newcomer = [3.614_100, 4.036_929, 2.977_737, 3.687_723, 3.555_556];
    assert_close(&model.predict(&[], &items), &newcomer);
    let generous = [4.307_050, 4.729_879, 3.670_686, 4.380_673, 4.248_505];
    assert_close(&model.predict(&[('a', 5.0)], &items), &generous);
}

#[test]
fn biased_mf_matches_numpy() {
    // From `reference/als.py`, which starts from the same random numbers.
    let model = mf().fit(&data()).unwrap();
    let items = ['a', 'b', 'c', 'd', 'z'];
    let newcomer = [3.565_058, 3.560_041, 3.543_821, 3.556_343, 3.555_556];
    assert_close(&model.predict(&[], &items), &newcomer);
    let likes_c = [1.104_758, 3.113_427, 4.884_792, 4.055_537, 3.557_646];
    assert_close(&model.predict(&[('c', 5.0), ('a', 1.0)], &items), &likes_c);
}

#[test]
fn ratings_that_cannot_be_used_change_nothing_and_the_later_of_two_counts() {
    for (name, model) in models() {
        let expected = model.predict(&[('a', 5.0), ('b', 1.0)], &['c']);
        let ratings = [
            ('a', 2.0),
            ('z', 1.0),
            ('b', 1.0),
            ('a', 5.0),
            ('c', f64::NAN),
            ('a', f64::INFINITY),
        ];
        assert_eq!(model.predict(&ratings, &['c']), expected, "{name}");
    }
}

#[test]
fn predictions_stay_within_the_ratings_seen() {
    for (name, model) in models() {
        let items = ['a', 'b', 'c', 'd'];
        assert_eq!(model.predict(&[('a', 1e6)], &items)[0], 5.0, "{name}");
        assert_eq!(model.predict(&[('a', -1e6)], &items)[0], 1.0, "{name}");
    }
}

#[test]
fn the_seed_decides_the_model() {
    let predict = |config: BiasedMF| config.fit(&data()).unwrap().predict(&[('a', 5.0)], &['b']);
    let config = mf().with_n_iterations(1);
    assert_eq!(
        predict(config.clone()),
        predict(config.clone().with_seed(0))
    );
    assert_ne!(predict(config.clone()), predict(config.with_seed(1)));
}

#[test]
fn bad_settings_and_empty_data_are_refused() {
    let bad = [
        (mf().with_n_factors(0), "n_factors"),
        (mf().with_n_iterations(0), "n_iterations"),
        (mf().with_l2(0.0), "l2"),
        (mf().with_l2(f64::NAN), "l2"),
        (mf().with_l2(f64::INFINITY), "l2"),
        // More factors than ratings, and next to nothing to settle the rest.
        (mf().with_n_factors(8).with_l2(1e-300), "l2"),
    ];
    for (config, setting) in bad {
        match config.fit(&data()) {
            Err(RecommendError::InvalidParameter { name, .. }) => assert_eq!(name, setting),
            other => panic!("{config:?} gave {other:?}"),
        }
    }
    for l2 in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let result = Bias::new().with_l2(l2).fit(&data());
        let refused = matches!(
            result,
            Err(RecommendError::InvalidParameter { name: "l2", .. })
        );
        assert!(refused, "{l2}");
    }
    let empty = Interactions::explicit(Vec::<(u32, char, f64)>::new()).unwrap();
    assert!(matches!(
        Bias::new().fit(&empty),
        Err(RecommendError::EmptyInput)
    ));
    assert!(matches!(mf().fit(&empty), Err(RecommendError::EmptyInput)));
}

/// Predicts how many ratings it was given.
struct Count;

impl Predict<char> for Count {
    fn predict(&self, ratings: &[(char, f64)], items: &[char]) -> Vec<f64> {
        let count = u32::try_from(ratings.len()).unwrap();
        vec![f64::from(count); items.len()]
    }
}

#[test]
fn errors_are_averaged_over_ratings_and_newcomers_count() {
    // User 0 has rated 2 items before, and user 9 none. So the errors are 1, 0 and 3.
    let test = [(0, 'c', 1.0), (0, 'd', 2.0), (9, 'a', 3.0)];
    let test = Interactions::explicit(test).unwrap();
    let report = evaluate_ratings(&Count, &data(), &test).unwrap();
    assert_close(
        &[report.rmse, report.mae],
        &[(10.0_f64 / 3.0).sqrt(), 4.0 / 3.0],
    );
    assert_eq!(report.n_ratings, 3);

    let empty = Interactions::explicit(Vec::new()).unwrap();
    let result = evaluate_ratings(&Count, &data(), &empty);
    assert!(matches!(result, Err(RecommendError::NothingToEvaluate)));
}
