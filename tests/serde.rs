//! Fitted models come back from storage the same, and broken ones are refused.
#![cfg(feature = "serde")]

use recommend::{
    ALS, Bias, BiasedMF, EASE, Fit, FittedALS, FittedBias, FittedBiasedMF, FittedEASE,
    FittedItemKNN, FittedNextItem, FittedPopularity, Interactions, ItemKNN, NextItem, Popularity,
    Predict, RP3beta, Recommend,
};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

fn data() -> Interactions<u32, String> {
    let rows = [(1, "a"), (1, "b"), (2, "a"), (2, "b"), (2, "c"), (3, "d")];
    Interactions::implicit(rows.map(|(user, item)| (user, item.to_owned())))
}

#[track_caller]
fn assert_comes_back<M>(model: &M)
where
    M: Recommend<String> + Serialize + DeserializeOwned,
{
    let saved = serde_json::to_string(model).unwrap();
    let loaded: M = serde_json::from_str(&saved).unwrap();
    for history in [
        vec![],
        vec!["a".to_owned()],
        vec!["b".to_owned(), "c".to_owned()],
    ] {
        assert_eq!(
            loaded.recommend(&history, 10),
            model.recommend(&history, 10)
        );
    }
}

#[test]
fn every_model_recommends_the_same_after_loading() {
    let data = data();
    let popularity = Popularity::new().fit(&data).unwrap();
    let knn = ItemKNN::new().fit(&data).unwrap();
    assert_comes_back(&popularity);
    assert_comes_back(&knn);
    assert_comes_back(&RP3beta::new().fit(&data).unwrap());
    assert_comes_back(&ALS::new().with_n_factors(2).fit(&data).unwrap());
    assert_comes_back(&EASE::new().with_l2(1.0).fit(&data).unwrap());
    assert_comes_back(&NextItem::new().with_l2(1.0).fit(&data).unwrap());
    assert_comes_back(&knn.with_fallback(popularity));
}

#[track_caller]
fn assert_predictions_come_back<M>(model: &M)
where
    M: Predict<String> + Serialize + DeserializeOwned,
{
    let saved = serde_json::to_string(model).unwrap();
    let loaded: M = serde_json::from_str(&saved).unwrap();
    let items = ["a", "b", "z"].map(str::to_owned);
    for ratings in [vec![], vec![("a".to_owned(), 5.0)]] {
        let pairs = loaded.predict(&ratings, &items).into_iter();
        for (loaded, saved) in pairs.zip(model.predict(&ratings, &items)) {
            // JSON can lose the last digit of an f64.
            assert!((loaded - saved).abs() < 1e-12, "{loaded} != {saved}");
        }
    }
}

#[test]
fn ratings_models_predict_the_same_after_loading() {
    let ratings = [(1, "a", 5.0), (1, "b", 3.0), (2, "a", 4.0), (3, "b", 1.0)];
    let ratings = ratings.map(|(user, item, rating)| (user, item.to_owned(), rating));
    let data = Interactions::explicit(ratings).unwrap();
    assert_predictions_come_back(&Bias::new().fit(&data).unwrap());
    assert_predictions_come_back(&BiasedMF::new().with_n_factors(2).fit(&data).unwrap());
}

#[track_caller]
fn assert_refused<M: DeserializeOwned>(saved: Value, reason: &str) {
    let error = serde_json::from_value::<M>(saved).err().unwrap();
    assert!(error.to_string().contains(reason), "{error}");
}

/// A saved model in the current format.
fn saved(mut model: Value) -> Value {
    model["format"] = json!(1);
    model
}

#[test]
fn a_model_that_does_not_fit_together_is_refused() {
    let ease = |weights| saved(json!({"weights": weights}));
    let reason = "an id appears twice";
    let weights = json!({"items": ["a", "a"], "weights": [0, 0, 0, 0]});
    assert_refused::<FittedEASE<char>>(ease(weights), reason);
    let reason = "the weights don't match the items";
    let weights = json!({"items": ["a", "b"], "weights": [0, 0]});
    assert_refused::<FittedEASE<char>>(ease(weights), reason);
    let knn = |neighbors| saved(json!({"neighbors": neighbors}));
    let reason = "the neighbours don't match the items";
    let none = json!({"items": ["a"], "neighbors": []});
    assert_refused::<FittedItemKNN<char>>(knn(none), reason);
    let unknown = json!({"items": ["a"], "neighbors": [[{"item": 1, "score": 1.0}]]});
    assert_refused::<FittedItemKNN<char>>(knn(unknown), reason);
    let als = |width, rows: Value| {
        let penalty = json!({"l2": 1.0, "unobserved_weight": 1.0});
        let factors = json!({"width": width, "rows": rows, "penalty": penalty});
        saved(json!({"items": ["a"], "factors": factors}))
    };
    let reason = "the factors don't come in whole rows";
    assert_refused::<FittedALS<char>>(als(0, json!([1.0])), reason);
    assert_refused::<FittedALS<char>>(als(2, json!([1.0])), reason);
    let reason = "the factors don't match the items";
    assert_refused::<FittedALS<char>>(als(1, json!([1.0, 1.0])), reason);
    let scale = json!({"mean": 3.0, "lowest": 1.0, "highest": 5.0});
    let bias = saved(json!({"items": ["a"], "biases": [], "scale": scale, "l2": 1.0}));
    assert_refused::<FittedBias<char>>(bias, "the biases don't match the items");
    let side = json!({"width": 2, "rows": [1.0]});
    let mf = saved(json!({"items": ["a"], "side": side, "scale": scale, "l2": 1.0}));
    assert_refused::<FittedBiasedMF<char>>(mf, "the factors don't match the items");
    let next =
        |recency, transitions| saved(json!({"transitions": transitions, "recency": recency}));
    let recency = json!({"ratio": 0.5, "window": 2});
    let transitions = json!({"items": ["a", "b"], "weights": [0, 0]});
    let reason = "the weights don't match the items";
    assert_refused::<FittedNextItem<char>>(next(recency, transitions), reason);
    let recency = json!({"ratio": 1.5, "window": 2});
    let transitions = json!({"items": ["a"], "weights": [0]});
    let reason = "the recency is out of range";
    assert_refused::<FittedNextItem<char>>(next(recency, transitions), reason);
}

#[test]
fn a_model_saved_in_another_format_is_refused() {
    let model = serde_json::to_value(Popularity::new().fit(&data()).unwrap()).unwrap();
    assert_eq!(model["format"], 1);
    let mut newer = model.clone();
    newer["format"] = json!(2);
    let reason = "the model was saved in format 2, and this version of recommend reads format 1";
    assert_refused::<FittedPopularity<String>>(newer, reason);
    // Models saved before formats were numbered, by 0.0.12 and earlier.
    let mut unnumbered = model;
    unnumbered.as_object_mut().unwrap().remove("format");
    assert_refused::<FittedPopularity<String>>(unnumbered, "missing field `format`");
}

#[test]
fn a_big_als_model_ranks_the_same_after_loading() {
    // Enough items that rankings score the longest factors first, which loading has to set up.
    let pairs = (0..2_000_u32)
        .flat_map(|user| (0..12_u32).map(move |step| (user, (user * 6 + step * 17) % 12_000)));
    let data = Interactions::implicit(pairs);
    let model = ALS::new().with_n_factors(8).fit(&data).unwrap();
    let saved = serde_json::to_vec(&model).unwrap();
    let loaded: FittedALS<u32> = serde_json::from_slice(&saved).unwrap();
    for history in [vec![], vec![6, 23], vec![11_994]] {
        let items = |model: &FittedALS<u32>| -> Vec<u32> {
            model.rank(&history).take(100).map(|r| *r.item).collect()
        };
        assert_eq!(items(&loaded), items(&model));
    }
}

#[test]
fn settings_come_back_and_missing_ones_are_the_defaults() {
    let als = ALS::new().with_l2(0.01).with_seed(7);
    let saved = serde_json::to_string(&als).unwrap();
    assert_eq!(serde_json::from_str::<ALS>(&saved).unwrap(), als);
    let rp3: RP3beta = serde_json::from_value(json!({"beta": 1.0})).unwrap();
    assert_eq!(rp3, RP3beta::new().with_beta(1.0));
    let error = serde_json::from_value::<EASE>(json!({"lambda": 1.0})).unwrap_err();
    assert!(
        error.to_string().contains("unknown field `lambda`"),
        "{error}"
    );
}

#[test]
fn ratings_settings_come_back_and_missing_ones_are_the_defaults() {
    let bias = Bias::new().with_l2(3.0);
    let saved = serde_json::to_string(&bias).unwrap();
    assert_eq!(serde_json::from_str::<Bias>(&saved).unwrap(), bias);
    let mf = BiasedMF::new().with_n_factors(4).with_seed(7);
    let saved = serde_json::to_string(&mf).unwrap();
    assert_eq!(serde_json::from_str::<BiasedMF>(&saved).unwrap(), mf);
    let mf: BiasedMF = serde_json::from_value(json!({"n_factors": 4})).unwrap();
    assert_eq!(mf, BiasedMF::new().with_n_factors(4));
    let error = serde_json::from_value::<Bias>(json!({"lamda": 1.0})).unwrap_err();
    assert!(
        error.to_string().contains("unknown field `lamda`"),
        "{error}"
    );
}

#[test]
fn reports_can_be_saved() {
    let data = data();
    let model = Popularity::new().fit(&data).unwrap();
    let (train, test) = data.split_last(1);
    let report = recommend::evaluate(&model, &train, &test, 2).unwrap();
    let saved = serde_json::to_value(report).unwrap();
    assert_eq!(saved["k"], 2);
    assert_eq!(
        serde_json::from_value::<recommend::RankingReport>(saved).unwrap(),
        report
    );
}

#[test]
fn rating_reports_can_be_saved() {
    let ratings = [(1, 'a', 5.0), (1, 'b', 3.0), (2, 'a', 4.0), (2, 'b', 2.0)];
    let data = Interactions::explicit(ratings).unwrap();
    let (train, test) = data.split_last(1);
    let model = Bias::new().fit(&train).unwrap();
    let report = recommend::evaluate_ratings(&model, &train, &test).unwrap();
    let saved = serde_json::to_value(report).unwrap();
    assert_eq!(saved["n_ratings"], 2);
    assert_eq!(
        serde_json::from_value::<recommend::RatingReport>(saved).unwrap(),
        report
    );
}
