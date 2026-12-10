//! A recommendation service in miniature: fit, share between threads, filter, fall back.
//! Run with `cargo run --example production`.

use std::collections::HashSet;
use std::sync::Arc;
use std::thread;

use recommend::{EASE, Fit, Interactions, Popularity, Recommend, Result};

// ANCHOR: service
/// What a web server's handlers share. Cheap to clone, and safe to use from every thread.
#[derive(Clone)]
struct Recommender {
    model: Arc<dyn Recommend<u64> + Send + Sync>,
    in_stock: Arc<HashSet<u64>>,
}

impl Recommender {
    fn fit(orders: &Interactions<u32, u64>, in_stock: HashSet<u64>) -> Result<Self> {
        let ease = EASE::new().with_l2(1.0).fit(orders)?;
        // Newcomers, and anyone EASE runs out for, get what sells.
        let model = ease.with_fallback(Popularity::new().fit(orders)?);
        Ok(Self {
            model: Arc::new(model),
            in_stock: Arc::new(in_stock),
        })
    }

    /// The `k` best items in stock for someone who bought these, oldest first.
    fn for_basket(&self, basket: &[u64], k: usize) -> Vec<u64> {
        let ranking = self.model.rank(basket);
        ranking
            .filter(|r| self.in_stock.contains(r.item))
            .take(k)
            .map(|r| *r.item)
            .collect()
    }
}
// ANCHOR_END: service

fn main() -> Result<()> {
    // ANCHOR: use
    // (customer, product) from the order history, oldest first.
    let orders = Interactions::implicit([
        (1, 100),
        (1, 101),
        (2, 100),
        (2, 101),
        (2, 102),
        (3, 102),
        (3, 103),
        (4, 100),
    ]);
    let service = Recommender::fit(&orders, HashSet::from([100, 101, 103]))?;

    let handlers: Vec<_> = [vec![100], vec![]]
        .into_iter()
        .map(|basket| {
            let service = service.clone();
            thread::spawn(move || service.for_basket(&basket, 2))
        })
        .collect();
    let lists: Vec<Vec<u64>> = handlers.into_iter().map(|h| h.join().unwrap()).collect();
    // ANCHOR_END: use
    println!("{lists:?}");
    // 102 goes with 100 but is out of stock; a newcomer gets the best sellers in stock.
    assert_eq!(lists, [vec![101, 103], vec![100, 101]]);
    Ok(())
}
