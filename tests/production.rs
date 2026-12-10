//! Leaving items out, falling back to another model and sharing models, with every model.

use std::sync::Arc;
use std::thread;

use recommend::{
    ALS, Bias, BiasedMF, EASE, Fit, Interactions, ItemKNN, NextItem, Popularity, Predict, RP3beta,
    Recommend, Recommendation,
};

/// a, b and c go together, a and b the most. d and e are a world of their own, and e is the more
/// popular.
fn data() -> Interactions<u32, char> {
    let histories = ["ab", "ab", "abc", "de", "e"];
    let rows = (0..).zip(histories);
    Interactions::implicit(rows.flat_map(|(user, items)| items.chars().map(move |i| (user, i))))
}

fn models() -> [(&'static str, Box<dyn Recommend<char>>); 6] {
    let data = data();
    [
        (
            "Popularity",
            Box::new(Popularity::new().fit(&data).unwrap()),
        ),
        ("ItemKNN", Box::new(ItemKNN::new().fit(&data).unwrap())),
        ("RP3beta", Box::new(RP3beta::new().fit(&data).unwrap())),
        (
            "ALS",
            Box::new(ALS::new().with_n_factors(2).fit(&data).unwrap()),
        ),
        (
            "EASE",
            Box::new(EASE::new().with_l2(1.0).fit(&data).unwrap()),
        ),
        (
            "NextItem",
            Box::new(NextItem::new().with_l2(1.0).fit(&data).unwrap()),
        ),
    ]
}

fn items(list: &[Recommendation<'_, char>]) -> String {
    list.iter().map(|r| *r.item).collect()
}

#[test]
fn recommend_is_the_start_of_rank() {
    for (name, model) in models() {
        let ranked: Vec<_> = model.rank(&['a']).collect();
        assert_eq!(model.recommend(&['a'], usize::MAX), ranked, "{name}");
        assert_eq!(model.recommend(&['a'], 1), ranked[..1], "{name}");
        assert_eq!(items(&ranked[..1]), "b", "{name}");
    }
}

#[test]
fn the_next_best_takes_the_place_of_an_item_left_out() {
    for (name, model) in models() {
        let mut list = model
            .rank(&['a'])
            .filter(|r| !['b', 'd', 'e'].contains(r.item));
        assert_eq!(list.next().unwrap().item, &'c', "{name}");
        assert_eq!(list.next(), None, "{name}");
    }
}

#[test]
fn a_fallback_fills_the_rest_without_repeats() {
    let data = data();
    let popularity = Popularity::new().fit(&data).unwrap();
    let model = ItemKNN::new().fit(&data).unwrap();
    let alone = model.clone();
    let model = model.with_fallback(popularity);

    assert_eq!(items(&model.recommend(&['a'], 1)), "b");
    assert_eq!(model.recommend(&['a'], 2), alone.recommend(&['a'], 2));

    let list = model.recommend(&['a'], 10);
    assert_eq!(items(&list), "bced");
    assert_eq!(list[..2], alone.recommend(&['a'], 10));
    assert!(list.is_sorted_by(|a, b| a.score >= b.score), "{list:?}");

    let list = model.rank(&['a']).filter(|r| !['c', 'e'].contains(r.item));
    let list: Vec<_> = list.collect();
    assert_eq!(items(&list), "bd");
}

#[test]
fn someone_with_no_history_gets_the_fallback_as_it_is() {
    let data = data();
    let popularity = Popularity::new().fit(&data).unwrap();
    let model = ItemKNN::new().fit(&data).unwrap();
    let model = model.with_fallback(popularity.clone());
    assert_eq!(model.recommend(&[], 3), popularity.recommend(&[], 3));
}

#[test]
fn score_gives_what_rank_does_and_none_for_the_rest() {
    let everything = ['a', 'b', 'c', 'd', 'e', 'z'];
    for (name, model) in models() {
        for history in [&['a'][..], &['a', 'd'], &['z'], &[]] {
            let ranked: Vec<_> = model.rank(history).collect();
            let scores = model.score(history, &everything);
            for (item, score) in everything.iter().zip(scores) {
                let listed = ranked.iter().find(|r| r.item == item).map(|r| r.score);
                assert_eq!(score, listed, "{name}, {history:?}, {item}");
            }
        }
    }
}

#[test]
fn borrowed_items_rank_as_owned_ones_do() {
    let plays = Interactions::implicit([("ana", "dune"), ("ana", "alien"), ("ben", "dune")]);
    let owned = plays.users().iter().flat_map(|user| {
        let history = plays.history(user).unwrap();
        history.map(|item| (user.to_string(), item.to_string()))
    });
    let model = ItemKNN::new()
        .fit(&Interactions::implicit(owned.collect::<Vec<_>>()))
        .unwrap();
    let borrowed: Vec<_> = model.rank_borrowed(&["dune"]).collect();
    let owned: Vec<_> = model.rank(&["dune".to_string()]).collect();
    assert_eq!(borrowed, owned);
    assert_eq!(borrowed[0].item, "alien");
}

#[test]
fn a_model_chosen_at_run_time_can_have_a_fallback() {
    let data = data();
    let chosen: Box<dyn Recommend<char>> = Box::new(ItemKNN::new().fit(&data).unwrap());
    let popular = Popularity::new().fit(&data).unwrap();
    let model = chosen.with_fallback(&popular);
    assert_eq!(items(&model.recommend(&['d'], 3)), "eab");
}

#[test]
fn models_can_be_shared_between_threads() {
    fn shareable<T: Send + Sync>(_: &T) {}
    let data = data();
    let ratings = Interactions::explicit([(1, 'a', 5.0), (2, 'b', 3.0)]).unwrap();
    shareable(&(
        Popularity::new().fit(&data).unwrap(),
        RP3beta::new().fit(&data).unwrap(),
        ALS::new().with_n_factors(2).fit(&data).unwrap(),
        EASE::new().with_l2(1.0).fit(&data).unwrap(),
        NextItem::new().with_l2(1.0).fit(&data).unwrap(),
        Bias::new().fit(&ratings).unwrap(),
        BiasedMF::new().with_n_factors(2).fit(&ratings).unwrap(),
    ));

    let shared = Arc::new(ItemKNN::new().fit(&data).unwrap());
    let other = Arc::clone(&shared);
    let there = thread::spawn(move || items(&other.recommend(&['a'], 2)));
    assert_eq!(there.join().unwrap(), items(&shared.recommend(&['a'], 2)));
}

#[test]
fn a_shared_model_recommends_and_predicts_as_the_model_does() {
    fn recommends<R: Recommend<char>>(model: R) -> String {
        items(&model.recommend(&['a'], 3))
    }
    fn predicts<P: Predict<char>>(model: P) -> Vec<f64> {
        model.predict(&[('a', 5.0)], &['a', 'b', 'z'])
    }
    let model = ItemKNN::new().fit(&data()).unwrap();
    let expected = recommends(&model);
    assert_eq!(recommends(Box::new(model.clone())), expected);
    assert_eq!(recommends(Arc::new(model)), expected);

    let ratings = Interactions::explicit([(1, 'a', 5.0), (1, 'b', 2.0), (2, 'b', 3.0)]).unwrap();
    let bias = Bias::new().fit(&ratings).unwrap();
    let mf = BiasedMF::new().with_n_factors(2).fit(&ratings).unwrap();
    let expected = (predicts(&bias), predicts(&mf));
    assert_eq!(
        (
            predicts(Box::new(bias.clone())),
            predicts(Box::new(mf.clone()))
        ),
        expected
    );
    assert_eq!((predicts(Arc::new(bias)), predicts(Arc::new(mf))), expected);
}
