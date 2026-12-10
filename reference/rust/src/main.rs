//! Fits `recommend`'s models on a prepared dataset and writes what they learned. Run by `bench.py`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use rayon::prelude::*;
use recommend::{
    ALS, Bias, BiasedMF, EASE, Fit, Interactions, ItemKNN, NextItem, Popularity, Predict, RP3beta,
    RankingReport, Recommend, Recommendation, evaluate, evaluate_new_items, evaluate_next,
    evaluate_ratings,
};

type Data = Interactions<u32, u32>;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [folder, k, model, setting] = args.as_slice() else {
        anyhow::bail!(
            "usage: reference <folder> <k> <knn|rp3|ease|als|new|next|ratings> <settings>"
        );
    };
    let folder = Path::new(folder);
    if model == "ratings" {
        return ratings(folder);
    }
    let k: usize = k.parse()?;
    if model == "next" {
        return next_items(folder, k);
    }
    if model == "new" {
        return new_items(folder, k, setting);
    }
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
        "rp3" => {
            let settings: Vec<&str> = setting.split(',').collect();
            let [n_neighbors, alpha, beta] = settings.as_slice() else {
                anyhow::bail!("rp3 takes n_neighbors,alpha,beta");
            };
            let config = RP3beta::new()
                .with_n_neighbors(n_neighbors.parse()?)
                .with_alpha(alpha.parse()?)
                .with_beta(beta.parse()?);
            let model = run(&config, &train, &test, k, &folder.join("rp3.bin"))?;
            let similar = train.items().iter().map(|item| {
                let similar = model.similar_items(item, usize::MAX);
                (*item, similar.expect("the model knows every training item"))
            });
            write(&folder.join("similar-rp3.bin"), similar)
        }
        "ease" => {
            let config = EASE::new().with_l2(setting.parse()?);
            run(&config, &train, &test, k, &folder.join("ease.bin"))?;
            Ok(())
        }
        "als" => {
            let settings: Vec<&str> = setting.split(',').collect();
            let [n_factors, n_iterations, l2, unobserved_weight, rest @ ..] = settings.as_slice()
            else {
                anyhow::bail!(
                    "als takes n_factors,n_iterations,l2,unobserved_weight[,weight_power]"
                );
            };
            let mut config = ALS::new()
                .with_n_factors(n_factors.parse()?)
                .with_n_iterations(n_iterations.parse()?)
                .with_l2(l2.parse()?)
                .with_unobserved_weight(unobserved_weight.parse()?);
            if let [weight_power] = rest {
                config = config.with_weight_power(weight_power.parse()?);
            }
            run(&config, &train, &test, k, &folder.join("als.bin"))?;
            Ok(())
        }
        other => anyhow::bail!("unknown model {other}"),
    }
}

/// Fits `ALS`, adds new items from a set of tags, and writes each test user's `k` best new ones.
fn new_items(folder: &Path, k: usize, set: &str) -> Result<()> {
    let train = Interactions::implicit(read(&folder.join("new-train.bin"))?);
    let test = Interactions::implicit(read(&folder.join("new-test.bin"))?);
    let tags = read(&folder.join(format!("tags-{set}.bin")))?;
    let model = ALS::new().fit(&train)?;
    let start = Instant::now();
    let model = model.with_new_items(tags.into_iter().map(|(item, tag)| (item, [tag])))?;
    let add = start.elapsed().as_secs_f64();

    let known: HashSet<u32> = train.items().iter().copied().collect();
    let histories: Vec<(u32, Vec<u32>)> = test
        .users()
        .iter()
        .filter_map(|user| Some((*user, train.history(user)?.copied().collect())))
        .collect();
    let lists: Vec<_> = histories
        .par_iter()
        .map(|(user, history)| {
            let new = model.rank(history).filter(|r| !known.contains(r.item));
            (*user, new.take(k).collect())
        })
        .collect();
    write(&folder.join("new.bin"), lists.into_iter())?;
    let report = evaluate_new_items(&model, &train, &test, k)?;
    println!("{{\"add_s\": {add}, \"report\": {}}}", json(&report));
    Ok(())
}

/// Fits `NextItem` with its defaults, writes each test user's `k` best, and compares it with
/// `Popularity` and `EASE` on the next item.
fn next_items(folder: &Path, k: usize) -> Result<()> {
    let train = Interactions::implicit(read(&folder.join("next-train.bin"))?);
    let test = Interactions::implicit(read(&folder.join("next-test.bin"))?);
    let start = Instant::now();
    let model = NextItem::new().fit(&train)?;
    let fit = start.elapsed().as_secs_f64();
    let lists: Vec<_> = test
        .users()
        .par_iter()
        .filter_map(|user| {
            let history: Vec<u32> = train.history(user)?.copied().collect();
            Some((*user, model.recommend(&history, k)))
        })
        .collect();
    write(&folder.join("next.bin"), lists.into_iter())?;

    let next = evaluate_next(&model, &train, &test, k)?;
    let popularity = evaluate_next(&Popularity::new().fit(&train)?, &train, &test, k)?;
    let ease = evaluate_next(&EASE::new().fit(&train)?, &train, &test, k)?;
    println!(
        "{{\"fit_s\": {fit}, \"next\": {}, \"popularity\": {}, \"ease\": {}}}",
        json(&next),
        json(&popularity),
        json(&ease),
    );
    Ok(())
}

/// Fits, times and evaluates the ratings models with their defaults, and writes `BiasedMF`'s
/// predictions.
fn ratings(folder: &Path) -> Result<()> {
    let train = Interactions::explicit(read_ratings(&folder.join("ratings-train.bin"))?)?;
    let test = Interactions::explicit(read_ratings(&folder.join("ratings-test.bin"))?)?;
    let start = Instant::now();
    let bias = Bias::new().fit(&train)?;
    let bias_fit = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mf = BiasedMF::new().fit(&train)?;
    let mf_fit = start.elapsed().as_secs_f64();

    let mut file = BufWriter::new(File::create(folder.join("biased-mf.bin"))?);
    for user in test.users() {
        let given: Vec<(u32, f64)> = train.ratings(user).into_iter().flatten().map(own).collect();
        let items: Vec<u32> = test
            .ratings(user)
            .into_iter()
            .flatten()
            .map(|r| *r.0)
            .collect();
        for (item, rating) in items.iter().zip(mf.predict(&given, &items)) {
            file.write_all(&user.to_le_bytes())?;
            file.write_all(&item.to_le_bytes())?;
            file.write_all(&rating.to_le_bytes())?;
        }
    }
    file.flush()?;

    let bias = evaluate_ratings(&bias, &train, &test)?;
    let mf = evaluate_ratings(&mf, &train, &test)?;
    println!(
        "{{\"bias\": {{\"rmse\": {}, \"mae\": {}, \"fit_s\": {bias_fit}}}, \
         \"mf\": {{\"rmse\": {}, \"mae\": {}, \"fit_s\": {mf_fit}}}}}",
        bias.rmse, bias.mae, mf.rmse, mf.mae,
    );
    Ok(())
}

fn own((item, rating): (&u32, f64)) -> (u32, f64) {
    (*item, rating)
}

/// `(user, item, rating)` records, as `write` makes them.
fn read_ratings(path: &Path) -> Result<Vec<(u32, u32, f64)>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let (records, _) = bytes.as_chunks::<16>();
    let record = |&[a, b, c, d, e, f, g, h, ref rating @ ..]: &[u8; 16]| {
        let user = u32::from_le_bytes([a, b, c, d]);
        let item = u32::from_le_bytes([e, f, g, h]);
        (user, item, f64::from_le_bytes(*rating))
    };
    Ok(records.iter().map(record).collect())
}

/// Fits, times and evaluates a model, and writes its recommendations to `path`.
fn run<C>(config: &C, train: &Data, test: &Data, k: usize, path: &Path) -> Result<C::Fitted>
where
    C: Fit<Data, Fitted: Recommend<u32> + Sync>,
{
    let start = Instant::now();
    let model = config.fit(train)?;
    let fit = start.elapsed().as_secs_f64();

    let histories: Vec<(u32, Vec<u32>)> = test
        .users()
        .iter()
        .filter_map(|user| Some((*user, train.history(user)?.copied().collect())))
        .collect();
    // Time about 2,000 of them one by one, evenly spread, then use every core for the results.
    let sample: Vec<_> = histories
        .iter()
        .step_by(histories.len().div_ceil(2000))
        .collect();
    let start = Instant::now();
    for (_, history) in &sample {
        black_box(model.recommend(history, k));
    }
    let recommend = start.elapsed().as_secs_f64() * 1e6 / f64::from(u32::try_from(sample.len())?);
    let recommended: Vec<_> = histories
        .par_iter()
        .map(|(_, history)| model.recommend(history, k))
        .collect();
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
        n_recommended,
        popularity,
        novelty,
        concentration,
        n_users,
        n_skipped,
        ..
    } = report;
    format!(
        "{{\"recall\": {recall}, \"ndcg\": {ndcg}, \"n_recommended\": {n_recommended}, \
         \"popularity\": {popularity}, \"novelty\": {novelty}, \
         \"concentration\": {concentration}, \"n_users\": {n_users}, \"n_skipped\": {n_skipped}}}"
    )
}
