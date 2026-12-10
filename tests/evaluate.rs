//! What recall, hit rate and NDCG come to, and who counts.

use recommend::{
    Interactions, Ranking, Recommend, RecommendError, Recommendation, evaluate, evaluate_new_items,
    evaluate_next,
};

/// Recommends these items in this order, whatever the history.
struct Fixed(&'static [char]);

impl Recommend<char> for Fixed {
    fn rank<'a>(&'a self, _history: &[char]) -> Ranking<'a, char> {
        let recommendation = |item| Recommendation { item, score: 1.0 };
        Box::new(self.0.iter().map(recommendation))
    }
}

/// Users 1, 2 and 3 have each seen `a`; user 9 makes the other items known.
fn train() -> Interactions<u32, char> {
    let seen = [(1, 'a'), (2, 'a'), (3, 'a')];
    Interactions::implicit(seen.into_iter().chain("bcde".chars().map(|item| (9, item))))
}

fn assert_close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
}

#[test]
fn scores_are_averaged_over_users() {
    let test = Interactions::implicit([(1, 'b'), (1, 'd'), (2, 'b'), (3, 'e')]);
    let report = evaluate(&Fixed(&['b', 'c']), &train(), &test, 2).unwrap();
    // User 1 finds one of two at the top: recall 0.5, NDCG 1 / (1 + 1 / log2(3)) = 0.613147.
    // User 2 finds the only one at the top: 1 and 1. User 3 finds nothing: 0 and 0.
    assert_close(report.recall, 0.5);
    assert_close(report.hit_rate, 2.0 / 3.0);
    assert_close(report.ndcg, 0.537_716);
    assert_eq!((report.n_users, report.n_skipped), (3, 0));
}

#[test]
fn ndcg_is_lower_when_the_item_is_further_down() {
    let test = Interactions::implicit([(1, 'd')]);
    let report = evaluate(&Fixed(&['b', 'c', 'd']), &train(), &test, 3).unwrap();
    assert_close(report.recall, 1.0);
    assert_close(report.ndcg, 0.5); // 1 / log2(4)
}

#[test]
fn recall_divides_by_every_relevant_item_and_ndcg_by_the_best_list_of_k() {
    let test = Interactions::implicit([(1, 'b'), (1, 'c'), (1, 'd'), (1, 'e')]);
    let report = evaluate(&Fixed(&['b']), &train(), &test, 1).unwrap();
    assert_close(report.recall, 0.25);
    assert_close(report.hit_rate, 1.0);
    assert_close(report.ndcg, 1.0);
}

#[test]
fn only_the_first_k_count_and_an_item_is_found_once() {
    let test = Interactions::implicit([(1, 'b'), (1, 'c')]);
    let report = evaluate(&Fixed(&['b', 'b', 'c']), &train(), &test, 2).unwrap();
    assert_close(report.recall, 0.5);
}

#[test]
fn items_already_seen_or_not_in_training_are_not_relevant() {
    let test = Interactions::implicit([(1, 'a'), (1, 'z'), (1, 'b')]);
    let report = evaluate(&Fixed(&['b']), &train(), &test, 1).unwrap();
    assert_close(report.recall, 1.0);
}

#[test]
fn users_who_cannot_be_scored_are_skipped_and_counted() {
    // 1 has only seen items, 2 only unknown ones, and 7 has no history.
    let test = Interactions::implicit([(1, 'a'), (2, 'z'), (7, 'b'), (3, 'b')]);
    let report = evaluate(&Fixed(&['b']), &train(), &test, 1).unwrap();
    assert_eq!((report.n_users, report.n_skipped), (1, 3));
    assert_close(report.recall, 1.0);
}

#[test]
fn nothing_to_score_and_k_of_zero_are_errors() {
    let test = Interactions::implicit([(7, 'b')]);
    let result = evaluate(&Fixed(&['b']), &train(), &test, 1);
    assert!(matches!(result, Err(RecommendError::NothingToEvaluate)));
    let result = evaluate(&Fixed(&['b']), &train(), &test, 0);
    assert!(matches!(
        result,
        Err(RecommendError::InvalidParameter { name: "k", .. })
    ));
}

#[test]
fn only_new_items_count_when_measuring_them() {
    // 1 chose a known item and two new ones, 2 only a known one, and 7 has no history.
    let test = Interactions::implicit([(1, 'b'), (1, 'y'), (1, 'z'), (2, 'b'), (7, 'z')]);
    let model = Fixed(&['b', 'x', 'c', 'z', 'y']);
    let report = evaluate_new_items(&model, &train(), &test, 2).unwrap();
    assert_eq!((report.n_users, report.n_skipped), (1, 2));
    // Its two best new items are x and z, which nobody in training chose.
    assert_close(report.recall, 0.5);
    assert_eq!(report.n_recommended, 2);
    assert_close(report.popularity, 0.0);
    // Nobody in training chose them, so each counts as chosen by 1 of the 4 users: 2 bits. The
    // new items are y and z, and x and z were recommended once each: counts 0, 1 and 1.
    assert_close(report.novelty, 2.0);
    assert_close(
        report.concentration,
        (-2.0 * 0.0 + 0.0 * 1.0 + 2.0 * 1.0) / (2.0 * 2.0),
    );

    let result = evaluate_new_items(&model, &train(), &test, 0);
    assert!(matches!(
        result,
        Err(RecommendError::InvalidParameter { name: "k", .. })
    ));
}

#[test]
fn only_the_very_next_item_counts_when_predicting_it() {
    // 1's next item is b, 2's is unknown, 3's was seen before, and 7 has no history.
    let test = Interactions::implicit([(1, 'b'), (1, 'c'), (2, 'z'), (2, 'b'), (3, 'a'), (7, 'b')]);
    let report = evaluate_next(&Fixed(&['c', 'b']), &train(), &test, 2).unwrap();
    assert_eq!((report.n_users, report.n_skipped), (1, 3));
    assert_close(report.recall, 1.0);
    assert_close(report.hit_rate, 1.0);
    assert_close(report.ndcg, 1.0 / 3_f64.log2());
}

/// Recommends `a` and `b` to whoever has seen `a`, and `e` to everyone else.
struct ByHistory;

impl Recommend<char> for ByHistory {
    fn rank<'a>(&'a self, history: &[char]) -> Ranking<'a, char> {
        let items: &'static [char] = if history.contains(&'a') {
            &['a', 'b']
        } else {
            &['e']
        };
        let recommendation = |item| Recommendation { item, score: 1.0 };
        Box::new(items.iter().map(recommendation))
    }
}

#[test]
fn breadth_and_popularity_cover_every_item_recommended_to_the_users_scored() {
    // 1 and 9 are scored; 2 has nothing relevant and 7 no history, so their lists don't count.
    let test = Interactions::implicit([(1, 'c'), (9, 'a'), (2, 'a'), (7, 'b')]);
    let report = evaluate(&ByHistory, &train(), &test, 2).unwrap();
    assert_eq!((report.n_users, report.n_skipped), (2, 2));
    // a, b and e. Of the 4 users in training, 3 chose a and 1 each of the rest.
    assert_eq!(report.n_recommended, 3);
    assert_close(report.popularity, (0.75 + 0.25 + 0.25) / 3.0);
    assert_close(report.novelty, (-0.75_f64.log2() + 2.0 + 2.0) / 3.0);
    // a, b and e once each, c and d never: counts 0, 0, 1, 1, 1.
    let weights = [-4.0, -2.0, 0.0, 2.0, 4.0];
    let counts = [0.0, 0.0, 1.0, 1.0, 1.0];
    let weighted: f64 = weights.iter().zip(counts).map(|(w, c)| w * c).sum();
    assert_close(report.concentration, weighted / (4.0 * 3.0));
}

#[test]
fn concentration_is_1_when_everyone_gets_the_same_item_and_0_when_shared_equally() {
    // Everyone who has a history is recommended e, out of the 5 items in training.
    let test = Interactions::implicit([(1, 'e'), (2, 'e'), (3, 'e')]);
    let report = evaluate(&Fixed(&['e']), &train(), &test, 1).unwrap();
    assert_close(report.concentration, 1.0);
    // Two users, a different item each, from a catalogue of exactly those two.
    let train = Interactions::implicit([(1, 'a'), (2, 'b')]);
    let test = Interactions::implicit([(1, 'b'), (2, 'a')]);
    let report = evaluate(&TheOther, &train, &test, 1).unwrap();
    assert_close(report.concentration, 0.0);
}

/// Recommends whichever of `a` and `b` the user hasn't seen: `b` after `a`, `a` otherwise.
struct TheOther;

impl Recommend<char> for TheOther {
    fn rank<'a>(&'a self, history: &[char]) -> Ranking<'a, char> {
        let items: &'static [char] = if history.contains(&'a') {
            &['b']
        } else {
            &['a']
        };
        let recommendation = |item| Recommendation { item, score: 1.0 };
        Box::new(items.iter().map(recommendation))
    }
}

#[test]
fn nothing_recommended_has_no_popularity() {
    let test = Interactions::implicit([(1, 'b')]);
    let report = evaluate(&Fixed(&[]), &train(), &test, 2).unwrap();
    assert_eq!(report.n_recommended, 0);
    assert_close(report.popularity, 0.0);
    assert_close(report.novelty, 0.0);
    assert_close(report.concentration, 0.0);
}

#[test]
fn a_report_of_one_says_so() {
    let test = Interactions::implicit([(1, 'b')]);
    let report = evaluate(&Fixed(&['b']), &train(), &test, 1).unwrap();
    let shown = report.to_string();
    assert!(
        shown.contains(", 1 item recommended,") && shown.contains("(1 user, "),
        "{shown}"
    );
}
