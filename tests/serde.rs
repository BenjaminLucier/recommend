//! Fitted models come back from storage the same, and broken ones are refused.
#![cfg(feature = "serde")]

use recommend::{
    ALS, EASE, Fit, FittedALS, FittedEASE, FittedItemKNN, Interactions, ItemKNN, Popularity,
    Recommend,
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
    assert_comes_back(&ALS::new().with_n_factors(2).fit(&data).unwrap());
    assert_comes_back(&EASE::new().with_l2(1.0).fit(&data).unwrap());
    assert_comes_back(&knn.with_fallback(popularity));
}

#[track_caller]
fn assert_refused<M: DeserializeOwned>(saved: Value, reason: &str) {
    let error = serde_json::from_value::<M>(saved).err().unwrap();
    assert!(error.to_string().contains(reason), "{error}");
}

#[test]
fn a_model_that_does_not_fit_together_is_refused() {
    let reason = "an id appears twice";
    assert_refused::<FittedEASE<char>>(
        json!({"items": ["a", "a"], "weights": [0, 0, 0, 0]}),
        reason,
    );
    let reason = "the weights don't match the items";
    assert_refused::<FittedEASE<char>>(json!({"items": ["a", "b"], "weights": [0, 0]}), reason);
    let reason = "the neighbours don't match the items";
    assert_refused::<FittedItemKNN<char>>(json!({"items": ["a"], "neighbors": []}), reason);
    let unknown = json!({"items": ["a"], "neighbors": [[{"item": 1, "score": 1.0}]]});
    assert_refused::<FittedItemKNN<char>>(unknown, reason);
    let als = |width, rows: Value| {
        let penalty = json!({"l2": 1.0, "unobserved_weight": 1.0});
        json!({"items": ["a"], "factors": {"width": width, "rows": rows, "penalty": penalty}})
    };
    let reason = "the factors don't come in whole rows";
    assert_refused::<FittedALS<char>>(als(0, json!([1.0])), reason);
    assert_refused::<FittedALS<char>>(als(2, json!([1.0])), reason);
    let reason = "the factors don't match the items";
    assert_refused::<FittedALS<char>>(als(1, json!([1.0, 1.0])), reason);
}
