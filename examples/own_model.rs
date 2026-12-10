//! A model of your own: implement `rank`, and the rest of the crate works with it.
//! Run with `cargo run --example own_model`.

use recommend::{
    Fit, Interactions, Popularity, Ranking, Recommend, Recommendation, Result, evaluate,
};

// ANCHOR: model
/// Recommends the items an editor picked, in the editor's order.
struct EditorsPicks {
    picks: Vec<&'static str>,
}

impl Recommend<&'static str> for EditorsPicks {
    fn rank<'a>(&'a self, history: &[&'static str]) -> Ranking<'a, &'static str> {
        let seen: Vec<&'static str> = history.to_vec();
        let n = self.picks.len();
        let unseen = self
            .picks
            .iter()
            .enumerate()
            .filter(move |(_, item)| !seen.contains(item));
        // Best first, so the first pick scores highest.
        Box::new(unseen.map(move |(rank, item)| Recommendation {
            item,
            #[expect(clippy::cast_precision_loss, reason = "a short list")]
            score: (n - rank) as f64,
        }))
    }
}
// ANCHOR_END: model

fn main() -> Result<()> {
    // ANCHOR: use
    let train = Interactions::implicit([("ana", "alien"), ("ben", "heat"), ("cleo", "dune")]);
    let test = Interactions::implicit([("ana", "dune"), ("ben", "dune")]);
    let picks = EditorsPicks {
        picks: vec!["dune", "alien", "heat"],
    };

    // `recommend`, `score`, `with_fallback` and `evaluate` all come with `rank`.
    assert_eq!(picks.recommend(&["dune"], 1)[0].item, &"alien");
    let model = picks.with_fallback(Popularity::new().fit(&train)?);
    let report = evaluate(&model, &train, &test, 1)?;
    // ANCHOR_END: use
    println!("{report}");
    assert_eq!(report.recall, 1.0);
    Ok(())
}
