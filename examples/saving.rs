//! Saving a fitted model, its settings and a report, and loading them again.
//! Run with `cargo run --example saving --features serde`.

use recommend::{EASE, Fit, FittedItemKNN, Interactions, ItemKNN, Recommend, Result};

fn main() -> Result<()> {
    let plays = Interactions::implicit([
        ("ana".to_string(), "alien".to_string()),
        ("ana".to_string(), "dune".to_string()),
        ("ben".to_string(), "alien".to_string()),
        ("ben".to_string(), "dune".to_string()),
    ]);

    // ANCHOR: model
    let model = ItemKNN::new().fit(&plays)?;
    // Any format serde supports. JSON here; a binary one is smaller and faster.
    let saved = serde_json::to_string(&model).expect("a model can be saved");
    let loaded: FittedItemKNN<String> = serde_json::from_str(&saved).expect("and loaded");
    let history = ["alien".to_string()];
    assert_eq!(
        loaded.recommend(&history, 10),
        model.recommend(&history, 10)
    );
    // ANCHOR_END: model
    assert!(saved.starts_with(r#"{"format":1,"#), "{saved}");

    // ANCHOR: settings
    // Settings use the names of their `with_` methods. Missing ones take their defaults.
    let settings: EASE = serde_json::from_str(r#"{"l2": 250.0}"#).expect("valid settings");
    assert_eq!(settings, EASE::new().with_l2(250.0));
    // A typo is refused rather than ignored.
    assert!(serde_json::from_str::<EASE>(r#"{"lambda": 250.0}"#).is_err());
    // ANCHOR_END: settings

    // ANCHOR: broken
    // A saved model is checked as it loads, so a broken one never reaches a user.
    let broken = r#"{"format":1,"neighbors":{"items":["a","a"],"neighbors":[[],[]]}}"#;
    let error = serde_json::from_str::<FittedItemKNN<String>>(broken).unwrap_err();
    assert!(error.to_string().contains("an id appears twice"));
    // ANCHOR_END: broken
    Ok(())
}
