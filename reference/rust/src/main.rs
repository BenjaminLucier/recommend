//! Fits `recommend`'s models on a prepared dataset and writes what they learned. Run by `bench.py`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use recommend::{
    Fit, Interactions, ItemKNN, Popularity, RankingReport, Recommend, Recommendation, evaluate,
};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [folder, k, n_neighbors] = args.as_slice() else {
        anyhow::bail!("usage: reference <folder> <k> <n_neighbors>");
    };
    let folder = Path::new(folder);
    let k: usize = k.parse()?;

    let train = read(&folder.join("train.bin"))?;
    let test = read(&folder.join("test.bin"))?;
    let start = Instant::now();
    let train = Interactions::implicit(train);
    let load = start.elapsed();
    let test = Interactions::implicit(test);

    let config = ItemKNN::new().with_n_neighbors(n_neighbors.parse()?);
    let start = Instant::now();
    let model = config.fit(&train)?;
    let fit = start.elapsed();

    let histories: Vec<(u32, Vec<u32>)> = test
        .users()
        .iter()
        .filter_map(|user| Some((*user, train.history(user)?.copied().collect())))
        .collect();
    let start = Instant::now();
    let recommended: Vec<_> = histories
        .iter()
        .map(|(_, history)| model.recommend(history, k))
        .collect();
    let recommend =
        start.elapsed().as_secs_f64() * 1e6 / f64::from(u32::try_from(histories.len())?);

    let start = Instant::now();
    let knn = evaluate(&model, &train, &test, k)?;
    let evaluating = start.elapsed();
    let popularity = evaluate(&Popularity::new().fit(&train)?, &train, &test, k)?;

    let users = histories.iter().map(|(user, _)| *user);
    write(&folder.join("recommended.bin"), users.zip(recommended))?;
    let similar = train.items().iter().map(|item| {
        let similar = model.similar_items(item, usize::MAX);
        (*item, similar.expect("the model knows every training item"))
    });
    write(&folder.join("similar.bin"), similar)?;

    println!(
        "{{\"n_users\": {}, \"n_items\": {}, \"n_interactions\": {}, \"load_s\": {}, \
         \"fit_s\": {}, \"recommend_us\": {recommend}, \"evaluate_s\": {}, \"knn\": {}, \
         \"popularity\": {}}}",
        train.n_users(),
        train.n_items(),
        train.n_interactions(),
        load.as_secs_f64(),
        fit.as_secs_f64(),
        evaluating.as_secs_f64(),
        json(&knn),
        json(&popularity),
    );
    Ok(())
}

/// `(user, item)` pairs of little-endian `u32`.
fn read(path: &Path) -> Result<Vec<(u32, u32)>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let (pairs, _) = bytes.as_chunks::<8>();
    let pair = |&[a, b, c, d, e, f, g, h]: &[u8; 8]| {
        (
            u32::from_le_bytes([a, b, c, d]),
            u32::from_le_bytes([e, f, g, h]),
        )
    };
    Ok(pairs.iter().map(pair).collect())
}

/// One `(u32, u32, f64)` record per recommendation: who or what it is for, the item, the score.
fn write<'a>(
    path: &Path,
    lists: impl Iterator<Item = (u32, Vec<Recommendation<'a, u32>>)>,
) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    for (key, list) in lists {
        for Recommendation { item, score } in list {
            file.write_all(&key.to_le_bytes())?;
            file.write_all(&item.to_le_bytes())?;
            file.write_all(&score.to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(())
}

fn json(report: &RankingReport) -> String {
    let RankingReport {
        recall,
        ndcg,
        n_users,
        n_skipped,
        ..
    } = report;
    format!(
        "{{\"recall\": {recall}, \"ndcg\": {ndcg}, \"n_users\": {n_users}, \
         \"n_skipped\": {n_skipped}}}"
    )
}
