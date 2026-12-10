//! Asking a model for items: lists, rankings, scores and fallbacks.
//! Run with `cargo run --example recommending`.

use std::sync::Arc;
use std::thread;

use recommend::{
    EASE, Fit, Interactions, ItemKNN, Popularity, RP3beta, Recommend, Recommendation, Result,
};

fn items<'a>(list: &[Recommendation<'a, String>]) -> Vec<&'a str> {
    list.iter().map(|r| r.item.as_str()).collect()
}

fn main() -> Result<()> {
    // Sci-fi fans and crime fans, and one of each. Oldest first.
    let rows = [
        ("ana", "alien"),
        ("ana", "dune"),
        ("ana", "arrival"),
        ("ben", "alien"),
        ("ben", "dune"),
        ("cleo", "dune"),
        ("cleo", "arrival"),
        ("dan", "heat"),
        ("dan", "ronin"),
        ("eve", "heat"),
        ("eve", "ronin"),
        ("eve", "drive"),
        ("fay", "alien"),
        ("fay", "heat"),
    ];
    let data =
        Interactions::implicit(rows.map(|(user, item)| (user.to_string(), item.to_string())));

    // ANCHOR: recommend
    let model = ItemKNN::new().fit(&data)?;
    let history = ["alien".to_string()];
    let top = model.recommend(&history, 3);
    // ANCHOR_END: recommend
    assert_eq!(items(&top), ["dune", "arrival", "heat"]);

    // ANCHOR: rank
    // Everything the model suggests, best first, computed as it is read.
    let in_stock = |item: &str| item != "dune";
    let page: Vec<_> = model
        .rank(&history)
        .filter(|r| in_stock(r.item))
        .skip(1) // The second page, of one.
        .take(1)
        .collect();
    // ANCHOR_END: rank
    assert_eq!(items(&page), ["heat"]);

    // ANCHOR: borrowed
    // A model of `String`s takes a history of `&str` without copying it by hand.
    let same: Vec<_> = model.rank_borrowed(&["alien"]).take(3).collect();
    // ANCHOR_END: borrowed
    assert_eq!(same, top);

    // ANCHOR: score
    // Search results from elsewhere, put in the model's order for someone who watched Alien.
    let results = ["heat", "arrival", "casablanca"].map(String::from);
    let scores = model.score(&history, &results);
    let mut ordered: Vec<_> = results.iter().zip(scores).collect();
    // Best first, with the ones the model has nothing to say for last.
    ordered.sort_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap());
    // ANCHOR_END: score
    assert_eq!(ordered[0].0, "arrival");
    assert_eq!(ordered[2], (&"casablanca".to_string(), None));

    // ANCHOR: more_like_this
    // A history of one item gives what goes with it: "more like this".
    let walk = RP3beta::new().fit(&data)?;
    let like_heat = walk.rank_borrowed(&["heat"]).take(2).collect::<Vec<_>>();
    // ANCHOR_END: more_like_this
    assert_eq!(items(&like_heat), ["ronin", "drive"]);

    // ANCHOR: fallback
    // EASE has nothing for an empty history. Popularity fills in, and the rest of short lists.
    let ease = EASE::new().with_l2(1.0).fit(&data)?;
    assert_eq!(ease.recommend(&[], 3).len(), 0);
    let model = ease.with_fallback(Popularity::new().fit(&data)?);
    let for_a_newcomer = model.recommend(&[], 3);
    // ANCHOR_END: fallback
    assert_eq!(items(&for_a_newcomer), ["alien", "dune", "heat"]);

    // ANCHOR: dyn
    // Chosen at run time, such as from a config file.
    let name = "rp3beta";
    let chosen: Box<dyn Recommend<String> + Send + Sync> = match name {
        "itemknn" => Box::new(ItemKNN::new().fit(&data)?),
        _ => Box::new(RP3beta::new().fit(&data)?),
    };
    // Shared between threads, such as a web server's, which needs `Send + Sync` above.
    let shared = Arc::new(chosen.with_fallback(Popularity::new().fit(&data)?));
    let handles: Vec<_> = ["alien", "heat"]
        .map(|item| {
            let model = Arc::clone(&shared);
            thread::spawn(move || model.recommend(&[item.to_string()], 1)[0].item.clone())
        })
        .into_iter()
        .collect();
    let firsts: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    // ANCHOR_END: dyn
    assert_eq!(firsts, ["dune", "ronin"]);
    Ok(())
}
