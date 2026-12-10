//! Models saved in every format so far still load, and give what they gave when they were saved.
//!
//! The files in `tests/saves` are never changed. A new format gets its own folder, written by
//! `cargo test --all-features --test old_saves -- --ignored`, which only adds missing files.
#![cfg(feature = "serde")]

use std::fs;
use std::path::PathBuf;

use recommend::{
    ALS, Bias, BiasedMF, EASE, Fit, FittedALS, FittedBias, FittedBiasedMF, FittedEASE,
    FittedItemKNN, FittedNextItem, FittedPopularity, FittedRP3beta, Interactions, ItemKNN,
    NextItem, Popularity, Predict, RP3beta, Recommend, WithFallback,
};
use serde::{Serialize, de::DeserializeOwned};

const FORMAT: u32 = 1;

fn folder(format: u32) -> PathBuf {
    [
        env!("CARGO_MANIFEST_DIR"),
        "tests",
        "saves",
        &format!("format-{format}"),
    ]
    .iter()
    .collect()
}

fn plays() -> Interactions<u32, String> {
    let histories = ["ab", "ab", "abc", "bcd", "de", "e", "ce"];
    let rows = (0..)
        .zip(histories)
        .flat_map(|(user, items)| items.chars().map(move |item| (user, item.to_string())));
    Interactions::implicit(rows.collect::<Vec<_>>())
}

fn ratings() -> Interactions<u32, String, recommend::Explicit> {
    let rows = [
        (0, 'a', 5.0),
        (0, 'b', 4.0),
        (1, 'a', 4.0),
        (1, 'c', 1.0),
        (2, 'b', 5.0),
    ];
    Interactions::explicit(rows.map(|(user, item, rating)| (user, item.to_string(), rating)))
        .unwrap()
}

/// Loads a saved model and checks that saving it again gives the same text.
#[track_caller]
fn load<M: Serialize + DeserializeOwned>(format: u32, name: &str) -> M {
    let saved = fs::read_to_string(folder(format).join(format!("{name}.json"))).unwrap();
    let model: M = serde_json::from_str(&saved).unwrap();
    assert_eq!(
        serde_json::to_string(&model).unwrap(),
        saved.trim_end(),
        "{name}"
    );
    model
}

fn recommended<M: Recommend<String>>(model: &M, history: &str) -> String {
    let history: Vec<String> = history.chars().map(String::from).collect();
    model
        .recommend(&history, 10)
        .iter()
        .map(|r| r.item.as_str())
        .collect()
}

/// A model saved in format 1, by name.
fn loaded<M>(name: &'static str) -> (&'static str, Box<dyn Recommend<String>>)
where
    M: Recommend<String> + Serialize + DeserializeOwned + 'static,
{
    (name, Box::new(load::<M>(1, name)))
}

#[test]
fn models_saved_in_format_1_still_load() {
    type S = String;
    // What each recommends after "a", and after "c" then "e".
    let checks = [
        (loaded::<FittedPopularity<S>>("popularity"), "bced", "bad"),
        (loaded::<FittedItemKNN<S>>("item_knn"), "bc", "dba"),
        (loaded::<FittedRP3beta<S>>("rp3beta"), "bc", "dba"),
        (loaded::<FittedALS<S>>("als"), "be", "ad"),
        (loaded::<FittedEASE<S>>("ease"), "be", "dba"),
        (loaded::<FittedNextItem<S>>("next_item"), "bce", "db"),
        (
            loaded::<WithFallback<FittedItemKNN<S>, FittedPopularity<S>>>("fallback"),
            "bced",
            "dba",
        ),
    ];
    for ((name, model), after_a, after_ce) in checks {
        assert_eq!(recommended(&model, "a"), after_a, "{name}");
        assert_eq!(recommended(&model, "ce"), after_ce, "{name}");
    }
}

#[test]
fn ratings_models_saved_in_format_1_still_load() {
    let items = ["a", "b", "c", "z"].map(String::from);
    let liked = [("a".to_owned(), 5.0)];
    let bias: FittedBias<String> = load(1, "bias");
    let mf: FittedBiasedMF<String> = load(1, "biased_mf");
    let checks: [(&str, &dyn Predict<String>, [f64; 4]); 2] = [
        (
            "bias",
            &bias,
            [
                4.190_519_323_671_498,
                4.116_243_961_352_657,
                3.552_838_164_251_208,
                3.961_896_135_265_701,
            ],
        ),
        (
            "biased_mf",
            &mf,
            [
                4.190_519_270_016_32,
                4.116_243_968_365_074,
                3.552_838_318_786_352,
                3.961_896_145_996_736,
            ],
        ),
    ];
    for (name, model, expected) in checks {
        let predicted = model.predict(&liked, &items);
        let close = predicted
            .iter()
            .zip(expected)
            .all(|(p, e)| (p - e).abs() < 1e-12);
        assert!(close, "{name}: {predicted:?}");
    }
}

#[track_caller]
fn write<M: Serialize>(name: &str, model: &M) {
    let path = folder(FORMAT).join(format!("{name}.json"));
    if !path.exists() {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, serde_json::to_string(model).unwrap() + "\n").unwrap();
    }
}

#[test]
#[ignore = "writes the saves for a new format"]
fn write_saves() {
    let plays = plays();
    let knn = ItemKNN::new().fit(&plays).unwrap();
    let popularity = Popularity::new().fit(&plays).unwrap();
    write("popularity", &popularity);
    write("item_knn", &knn);
    write("rp3beta", &RP3beta::new().fit(&plays).unwrap());
    write("als", &ALS::new().with_n_factors(4).fit(&plays).unwrap());
    write("ease", &EASE::new().with_l2(1.0).fit(&plays).unwrap());
    write(
        "next_item",
        &NextItem::new().with_l2(1.0).fit(&plays).unwrap(),
    );
    write("fallback", &knn.with_fallback(popularity));
    let ratings = ratings();
    write("bias", &Bias::new().fit(&ratings).unwrap());
    write(
        "biased_mf",
        &BiasedMF::new().with_n_factors(2).fit(&ratings).unwrap(),
    );
}
