//! Fits `recommend`'s models on a prepared dataset and writes what they learned. Run by `bench.py`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use recommend::{
    EASE, Fit, Interactions, ItemKNN, Popularity, RankingReport, Recommend, Recommendation,
    evaluate,
};

type Data = Interactions<u32, u32>;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [folder, k, model, setting] = args.as_slice() else {
        anyhow::bail!("usage: reference <folder> <k> <knn|ease> <n_neighbors|l2>");
    };
    let folder = Path::new(folder);
    let k: usize = k.parse()?;
    let train = Interactions::implicit(read(&folder.join("train.bin"))?);
    let test = Interactions::implicit(read(&folder.join("test.bin"))?);

    match model.as_str() {
        "knn" => {
            let config = ItemKNN::new().with_n_neighbors(setting.parse()?);
            let model = run(&config, &train, &test, k, &folder.join("knn.bin"))?;
            let similar = train.items().iter().map(|item| {
                let similar = model.similar_items(item, usize::MAX);
                (*item, similar.expect("the model knows every training item"))
            });
            write(&folder.join("similar.bin"), similar)
        }
        "ease" => {
            let config = EASE::new().with_l2(setting.parse()?);
            run(&config, &train, &test, k, &folder.join("ease.bin"))?;
            Ok(())
        }
        other => anyhow::bail!("unknown model {other}"),
    }
}

/// Fits, times and evaluates a model, and writes its recommendations to `path`.
fn run<C>(config: &C, train: &Data, test: &Data, k: usize, path: &Path) -> Result<C::Fitted>
where
    C: Fit<Data, Fitted: Recommend<u32>>,
{
    let start = Instant::now();
    let model = config.fit(train)?;
    let fit = start.elapsed().as_secs_f64();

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
    let users = histories.iter().map(|(user, _)| *user);
    write(path, users.zip(recommended))?;

    let report = evaluate(&model, train, test, k)?;
    let popularity = evaluate(&Popularity::new().fit(train)?, train, test, k)?;
    println!(
        "{{\"n_users\": {}, \"n_items\": {}, \"n_interactions\": {}, \"fit_s\": {fit}, \
         \"recommend_us\": {recommend}, \"report\": {}, \"popularity\": {}}}",
        train.n_users(),
        train.n_items(),
        train.n_interactions(),
        json(&report),
        json(&popularity),
    );
    Ok(model)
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
