"""Checks the models and evaluate against implicit, NumPy and SciPy on real data, and times them.

Usage: uv run bench.py [ml-1m] [ml-20m] [gowalla]
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

import als
import next_item
import rp3beta
from prepare import RECORD, SOURCES, prepare, prepare_new_items, prepare_ratings, prepare_sequences

HERE = Path(__file__).parent
K = 10
N_NEIGHBORS = 20
L2 = 500
# gowalla has far too many items for it.
EASE_DATASETS = ("ml-1m", "ml-20m")
# ALS's defaults.
N_FACTORS, N_ITERATIONS, ALS_L2, UNOBSERVED_WEIGHT = 64, 8, 0.0003, 0.1
# The NumPy version is too slow for the others.
ALS_CHECKED = ("ml-1m",)
# RP3beta's defaults.
RP3_NEIGHBORS, RP3_ALPHA, RP3_BETA = 100, 0.5, 0.5
# SciPy runs out of memory comparing every pair of items in the others.
RP3_CHECKED = ("ml-1m",)


def run(*command: str | Path) -> dict:
    """What the command printed, as JSON, and its peak memory."""
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        output = process.stdout.read()
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode != 0:
        raise SystemExit(f"{command[0]} failed")
    unit = 1 if sys.platform == "darwin" else 1024
    return json.loads(output) | {"peak_mb": usage.ru_maxrss * unit / 1e6}


def top(keys: np.ndarray, scores: np.ndarray, n_keys: int, n: int) -> np.ndarray:
    """Each key's n best scores, best first, filled up with 0. Ties can't change it."""
    order = np.lexsort((-scores, keys))
    keys, scores = keys[order], scores[order]
    rank = np.arange(len(keys)) - np.searchsorted(keys, keys)
    table = np.zeros((n_keys, n))
    table[keys[rank < n], rank[rank < n]] = scores[rank < n]
    return table


def metrics(
    users: np.ndarray, items: np.ndarray, ranks: np.ndarray, relevant: csr_matrix
) -> tuple[float, float]:
    """Recall and NDCG at K, written separately from evaluate."""
    found = np.asarray(relevant[users, items]).ravel()
    n_relevant = np.diff(relevant.indptr)
    scored = n_relevant > 0
    discounts = 1 / np.log2(np.arange(K) + 2)
    hits = np.bincount(users, found, len(n_relevant))[scored]
    gains = np.bincount(users, found * discounts[ranks], len(n_relevant))[scored]
    best = np.cumsum(discounts)[np.minimum(n_relevant[scored], K) - 1]
    return float((hits / n_relevant[scored]).mean()), float((gains / best).mean())


def breadth(
    users: np.ndarray, items: np.ndarray, relevant: csr_matrix, chosen: tuple[np.ndarray, int]
) -> dict[str, float]:
    """How many different items the users scored were recommended, how popular and novel those
    recommendations were on average, and how unevenly they were spread over the catalogue as a
    Gini index, written separately from evaluate."""
    chosen_by, n_train_users = chosen
    items = items[np.diff(relevant.indptr)[users] > 0]
    share = chosen_by / n_train_users
    counts = np.bincount(items, minlength=len(chosen_by))
    ordered = np.sort(counts[(chosen_by > 0) | (counts > 0)])
    n, total = len(ordered), ordered.sum()
    weights = 2 * np.arange(1, n + 1) - n - 1
    if len(items) == 0:
        return {"n_recommended": 0, "popularity": 0.0, "novelty": 0.0, "concentration": 0.0}
    return {
        "n_recommended": int(np.count_nonzero(counts)),
        "popularity": float(share[items].mean()),
        "novelty": float(-np.log2(np.maximum(share[items], 1 / n_train_users)).mean()),
        "concentration": float(weights @ ordered / ((n - 1) * total)) if n > 1 else 0.0,
    }


def chosen_by(histories: csr_matrix) -> tuple[np.ndarray, int]:
    """How many users in training chose each item, and how many users there are in training."""
    n_train_users = np.count_nonzero(np.diff(histories.indptr))
    return np.bincount(histories.indices, minlength=histories.shape[1]), n_train_users


def relevant_items(train: np.ndarray, test: np.ndarray, shape: tuple[int, int]) -> csr_matrix:
    """What each user chose in the test data that is new to them and known from training."""
    known_user, known_item = np.zeros(shape[0], bool), np.zeros(shape[1], bool)
    known_user[train[:, 0]] = True
    known_item[train[:, 1]] = True
    test = test[known_user[test[:, 0]] & known_item[test[:, 1]]]
    codes = np.setdiff1d(*(p[:, 0].astype(np.int64) * shape[1] + p[:, 1] for p in (test, train)))
    return csr_matrix((np.ones(len(codes)), np.divmod(codes, shape[1])), shape=shape)


def expected_scores(histories: csr_matrix, similar: csr_matrix, users: np.ndarray) -> np.ndarray:
    """Each user's K best scores as a plain matrix product, without the items they have."""
    table = np.zeros((histories.shape[0], K))
    for chunk in np.array_split(users, len(users) // 2000 + 1):
        own = histories[chunk]
        scores = own @ similar
        scores = (scores - scores.multiply(own)).tocoo()
        table[chunk] = top(scores.row, scores.data, len(chunk), K)
    return table


def best_scores(scores: np.ndarray, own: csr_matrix) -> np.ndarray:
    """Each row's K best scores without its own items. Scores of 0 and below don't count."""
    scores[own.nonzero()] = 0
    best = -np.sort(-np.partition(scores, -K, axis=1)[:, -K:], axis=1)
    return np.maximum(best, 0)


def expected_als_scores(histories: csr_matrix, users: np.ndarray) -> np.ndarray:
    """Each user's K best ALS scores, fitted in NumPy."""
    items = als.fit(histories, N_FACTORS, N_ITERATIONS, ALS_L2, UNOBSERVED_WEIGHT)
    factors = als.solve(histories, items, ALS_L2, UNOBSERVED_WEIGHT)
    table = np.zeros((histories.shape[0], K))
    table[users] = best_scores(factors[users] @ items.T, histories[users])
    return table


def expected_ease_scores(histories: csr_matrix, users: np.ndarray) -> np.ndarray:
    """Each user's K best EASE scores, with NumPy's inverse."""
    gram = (histories.T @ histories).toarray()
    gram[np.diag_indices_from(gram)] += L2
    weights = np.linalg.inv(gram)
    weights /= -np.diag(weights).copy()
    np.fill_diagonal(weights, 0)
    table = np.zeros((histories.shape[0], K))
    for chunk in np.array_split(users, len(users) // 2000 + 1):
        own = histories[chunk]
        table[chunk] = best_scores(own @ weights, own)
    return table


def check_rp3(
    folder: Path, histories: csr_matrix, report: dict, users: np.ndarray, relevant: csr_matrix
) -> tuple[float, float, float]:
    """The largest differences in RP3beta's neighbours' similarities, in the recommendations' scores
    and in their recall and NDCG."""
    similar = np.fromfile(folder / "similar-rp3.bin", RECORD)
    n_items = histories.shape[1]
    walk = rp3beta.similarities(histories, RP3_ALPHA, RP3_BETA).tocoo()
    similarity_gap = np.abs(
        top(similar["key"], similar["score"], n_items, RP3_NEIGHBORS)
        - top(walk.row, walk.data, n_items, RP3_NEIGHBORS)
    ).max()
    matrix = csr_matrix(
        (similar["score"], (similar["key"], similar["item"])), shape=(n_items, n_items)
    )
    expected = expected_scores(histories, matrix, users)
    chosen = chosen_by(histories)
    return similarity_gap, *check_model(folder / "rp3.bin", report, expected, relevant, chosen)


def check_model(
    path: Path,
    report: dict,
    expected: np.ndarray,
    relevant: csr_matrix,
    chosen: tuple[np.ndarray, int],
) -> tuple[float, float]:
    """The largest differences in the recommendations' scores, and in their recall, NDCG, number
    of items, popularity, novelty and concentration."""
    recommended = np.fromfile(path, RECORD)
    users = recommended["key"]
    score_gap = np.abs(top(users, recommended["score"], len(expected), K) - expected).max()
    starts = np.flatnonzero(np.diff(users, prepend=-1))
    ranks = np.arange(len(users)) - np.repeat(starts, np.diff(starts, append=len(users)))
    recall, ndcg = metrics(users, recommended["item"], ranks, relevant)
    ours = breadth(users, recommended["item"], relevant, chosen)
    metric_gap = max(
        abs(recall - report["recall"]),
        abs(ndcg - report["ndcg"]),
        *(abs(value - report[name]) for name, value in ours.items()),
    )
    return score_gap, metric_gap


def bench(name: str) -> None:
    folder = prepare(name)
    binary = HERE / "rust/target/release/reference"
    knn = run(binary, folder, str(K), "knn", str(N_NEIGHBORS))
    implicit = run(sys.executable, HERE / "implicit_knn.py", folder, str(K), str(N_NEIGHBORS))

    train, test = (
        np.fromfile(folder / f"{part}.bin", "<u4").reshape(-1, 2) for part in ("train", "test")
    )
    n_users, n_items = (int(n) + 1 for n in np.maximum(train.max(axis=0), test.max(axis=0)))
    pairs = np.unique(train, axis=0)
    histories = csr_matrix((np.ones(len(pairs)), pairs.T), shape=(n_users, n_items))
    relevant = relevant_items(train, test, (n_users, n_items))
    chosen = chosen_by(histories)
    similar = np.fromfile(folder / "similar.bin", RECORD)
    theirs = np.load(folder / "implicit.npz")

    # The same neighbour similarities as implicit, leaving out each item itself.
    keys = np.repeat(np.arange(n_items), np.diff(theirs["indptr"]))
    other = keys != theirs["indices"]
    similarity_gap = np.abs(
        top(similar["key"], similar["score"], n_items, N_NEIGHBORS)
        - top(keys[other], theirs["data"][other], n_items, N_NEIGHBORS)
    ).max()
    matrix = csr_matrix(
        (similar["score"], (similar["key"], similar["item"])), shape=(n_items, n_items)
    )
    expected = expected_scores(histories, matrix, theirs["users"])
    gaps = [
        similarity_gap,
        *check_model(folder / "knn.bin", knn["report"], expected, relevant, chosen),
    ]
    differ = max(gaps) > 1e-9

    rows, ranks = np.nonzero(theirs["items"] >= 0)
    their_users, their_items = theirs["users"][rows], theirs["items"][rows, ranks]
    implicit_recall, implicit_ndcg = metrics(their_users, their_items, ranks, relevant)
    implicit_breadth = breadth(their_users, their_items, relevant, chosen)
    results = [
        ("`Popularity`", knn["popularity"], None),
        ("`ItemKNN`", knn["report"], knn),
        (
            "implicit's kNN",
            {"recall": implicit_recall, "ndcg": implicit_ndcg} | implicit_breadth,
            implicit,
        ),
    ]

    print(
        f"\n{name}: {knn['n_users']:,} users, {knn['n_items']:,} items, "
        f"{knn['n_interactions']:,} interactions, longest history "
        f"{np.diff(histories.indptr).max():,}; {knn['report']['n_users']:,} users scored, "
        f"{knn['report']['n_skipped']:,} skipped"
    )
    print(
        "ItemKNN's largest differences: similarity {:.1e}, score {:.1e}, metric {:.1e}".format(
            *gaps
        )
    )

    if name in EASE_DATASETS:
        ease = run(binary, folder, str(K), "ease", str(L2))
        expected = expected_ease_scores(histories, theirs["users"])
        gaps = check_model(folder / "ease.bin", ease["report"], expected, relevant, chosen)
        # Its weights are f32, so its scores are only that close.
        differ |= gaps[0] > 1e-5 or gaps[1] > 1e-9
        results.append(("`EASE`", ease["report"], ease))
        print("EASE's largest differences: score {:.1e}, metric {:.1e}".format(*gaps))

    rp3 = run(binary, folder, str(K), "rp3", f"{RP3_NEIGHBORS},{RP3_ALPHA},{RP3_BETA}")
    results.append(("`RP3beta`", rp3["report"], rp3))
    if name in RP3_CHECKED:
        gaps = check_rp3(folder, histories, rp3["report"], theirs["users"], relevant)
        differ |= max(gaps) > 1e-9
        print(
            "RP3beta's largest differences: similarity {:.1e}, score {:.1e}, metric {:.1e}".format(
                *gaps
            )
        )

    settings = f"{N_FACTORS},{N_ITERATIONS},{ALS_L2},{UNOBSERVED_WEIGHT}"
    ours = run(binary, folder, str(K), "als", settings)
    results.append(("`ALS`", ours["report"], ours))
    if name in ALS_CHECKED:
        # The crate numbers items as they first appear, which decides where their factors start.
        _, first = np.unique(train[:, 1], return_index=True)
        appeared = train[np.sort(first), 1]
        expected = expected_als_scores(histories[:, appeared], theirs["users"])
        gaps = check_model(folder / "als.bin", ours["report"], expected, relevant, chosen)
        # It rounds to f32 after every step.
        differ |= gaps[0] > 1e-4 or gaps[1] > 1e-9
        print("ALS's largest differences: score {:.1e}, metric {:.1e}".format(*gaps))

    print(
        "\n| model | recall@10 | NDCG@10 | items | novelty | concentration | fit "
        "| recommend, per user | peak memory |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for label, scores, usage in results:
        cells = ["", "", ""]
        if usage:
            cells = [
                f"{usage['fit_s']:.2f} s",
                f"{usage['recommend_us']:.0f} µs",
                f"{usage['peak_mb']:,.0f} MB",
            ]
        print(
            f"| {label} | {scores['recall']:.4f} | {scores['ndcg']:.4f} "
            f"| {scores['n_recommended']:,} | {scores['novelty']:.2f} "
            f"| {scores['concentration']:.4f} | {' | '.join(cells)} |"
        )

    if differ:
        raise SystemExit(f"{name}: results differ")


def bench_new_items(name: str) -> None:
    folder, sets = prepare_new_items(name)
    train, test = (
        np.fromfile(folder / f"new-{part}.bin", "<u4").reshape(-1, 2) for part in ("train", "test")
    )
    n_users, n_items = (int(n) + 1 for n in np.maximum(train.max(axis=0), test.max(axis=0)))
    # Users who only chose new films have no history to recommend from.
    scored = test[np.isin(test[:, 0], train[:, 0])]
    relevant = csr_matrix((np.ones(len(scored)), scored.T), shape=(n_users, n_items))
    users = np.unique(scored[:, 0])

    # The best list that is the same for everyone. Nobody could know it in advance.
    popular = np.argsort(-np.bincount(test[:, 1], minlength=n_items), kind="stable")[:K]
    everyone = np.repeat(users, K), np.tile(popular, len(users)), np.tile(np.arange(K), len(users))
    results = [("the most chosen, which nobody could know yet", metrics(*everyone, relevant), None)]
    gaps = []
    for kind in sets:
        ours = run(HERE / "rust/target/release/reference", folder, str(K), "new", kind)
        report = ours["report"]
        results.append((f"`ALS`, {kind}", (report["recall"], report["ndcg"]), ours["add_s"]))
        recommended = np.fromfile(folder / "new.bin", RECORD)
        keys = recommended["key"]
        starts = np.flatnonzero(np.diff(keys, prepend=-1))
        ranks = np.arange(len(keys)) - np.repeat(starts, np.diff(starts, append=len(keys)))
        recall, ndcg = metrics(keys, recommended["item"], ranks, relevant)
        # Metrics must be 1e5 times closer than scores, which are rounded to f32.
        gaps += [abs(recall - report["recall"]) * 1e5, abs(ndcg - report["ndcg"]) * 1e5]
        if name in ALS_CHECKED:
            expected = expected_new_scores(train, folder / f"tags-{kind}.bin", n_users, n_items)
            scores = top(keys, recommended["score"], n_users, K)
            gaps.append(np.abs(scores[users] - expected[users]).max())

    new = len(np.unique(test[:, 1]))
    print(f"\n{name}, {new:,} new films; largest difference {max(gaps):.1e}\n")
    print("| new films by | recall | NDCG | add |")
    print("| --- | --- | --- | --- |")
    for label, (recall, ndcg), add in results:
        print(f"| {label} | {recall:.4f} | {ndcg:.4f} | {'' if add is None else f'{add:.2f} s'} |")
    if max(gaps) > 1e-4:
        raise SystemExit(f"{name}: new items differ")


def expected_new_scores(train: np.ndarray, path: Path, n_users: int, n_items: int) -> np.ndarray:
    """Each user's K best scores for new items, fitted in NumPy."""
    _, first = np.unique(train[:, 1], return_index=True)
    # The crate numbers items as they first appear, which decides where their factors start.
    known = train[np.sort(first), 1]
    pairs = np.fromfile(path, "<u4").reshape(-1, 2)
    tags = np.zeros((n_items, int(pairs[:, 1].max()) + 1))
    tags[pairs[:, 0], pairs[:, 1]] = 1
    histories = csr_matrix((np.ones(len(train)), train.T), shape=(n_users, n_items))[:, known]
    factors = als.fit(histories, N_FACTORS, N_ITERATIONS, ALS_L2, UNOBSERVED_WEIGHT)
    new = np.setdiff1d(np.arange(n_items), known)
    guesses = als.guess_factors(tags[known], factors, tags[new])
    histories.resize(n_users, n_items)
    people = als.solve(histories, np.vstack([factors, guesses]), ALS_L2, UNOBSERVED_WEIGHT)
    return np.maximum(-np.sort(-(people @ guesses.T), axis=1)[:, :K], 0)


def bench_next(name: str) -> None:
    folder = prepare_sequences(name)
    ours = run(HERE / "rust/target/release/reference", folder, str(K), "next", "default")
    train, test = (
        np.fromfile(folder / f"next-{part}.bin", "<u4").reshape(-1, 2) for part in ("train", "test")
    )
    n_users, n_items = (int(n) + 1 for n in np.maximum(train.max(axis=0), test.max(axis=0)))
    # The rows are in time order across everyone. Each user's stay in order when grouped.
    by_user = train[np.argsort(train[:, 0], kind="stable")]
    starts = np.r_[0, np.flatnonzero(np.diff(by_user[:, 0])) + 1]
    histories = np.split(by_user[:, 1], starts[1:])
    users = by_user[starts, 0]
    weights = next_item.fit(histories, n_items, 300, 5)
    expected = np.zeros((n_users, K))
    for user, history in zip(users, histories, strict=True):
        scores = next_item.scores(weights, history, 5)
        expected[user] = np.maximum(-np.sort(-scores)[:K], 0)

    recommended = np.fromfile(folder / "next.bin", RECORD)
    keys = recommended["key"]
    starts = np.flatnonzero(np.diff(keys, prepend=-1))
    ranks = np.arange(len(keys)) - np.repeat(starts, np.diff(starts, append=len(keys)))
    # A film that isn't in the training data can't be predicted, so its user isn't scored.
    scored = test[np.isin(test[:, 1], train[:, 1]) & np.isin(test[:, 0], train[:, 0])]
    relevant = csr_matrix((np.ones(len(scored)), scored.T), shape=(n_users, n_items))
    recall, ndcg = metrics(keys, recommended["item"], ranks, relevant)
    score_gap = np.abs(top(keys, recommended["score"], n_users, K) - expected).max()
    metric_gap = max(abs(recall - ours["next"]["recall"]), abs(ndcg - ours["next"]["ndcg"]))

    print(
        f"\n{name}, the next film; largest differences: score {score_gap:.1e}, "
        f"metric {metric_gap:.1e}\n"
    )
    print("| model | hit rate@10 | NDCG@10 | fit |")
    print("| --- | --- | --- | --- |")
    for label, key in (("`Popularity`", "popularity"), ("`EASE`", "ease"), ("`NextItem`", "next")):
        fit = f"{ours['fit_s']:.2f} s" if key == "next" else ""
        print(f"| {label} | {ours[key]['recall']:.4f} | {ours[key]['ndcg']:.4f} | {fit} |")
    # Its weights are f32, so its scores are only that close.
    if score_gap > 1e-5 or metric_gap > 1e-9:
        raise SystemExit(f"{name}: next items differ")


def bench_ratings(name: str) -> None:
    folder = prepare_ratings(name)
    ours = run(HERE / "rust/target/release/reference", folder, str(K), "ratings", "default")
    print(f"\n{name}, ratings")

    train, test, predicted = (
        np.fromfile(folder / f"{part}.bin", RECORD)
        for part in ("ratings-train", "ratings-test", "biased-mf")
    )
    # The same ratings in the same order, to compare with what the crate wrote user by user.
    test = test[np.lexsort((test["item"], test["key"]))]
    predicted = predicted[np.lexsort((predicted["item"], predicted["key"]))]
    errors = predicted["score"] - test["score"]
    gaps = [abs(np.sqrt(np.mean(errors**2)) - ours["mf"]["rmse"])]
    gaps.append(abs(np.mean(np.abs(errors)) - ours["mf"]["mae"]))
    if name in ALS_CHECKED:
        _, first = np.unique(train["item"], return_index=True)
        # The crate numbers items as they first appear, which decides where their factors start.
        appeared = train["item"][np.sort(first)]
        number = np.full(int(max(train["item"].max(), test["item"].max())) + 1, len(appeared))
        number[appeared] = np.arange(len(appeared))
        shape = (int(max(train["key"].max(), test["key"].max())) + 1, len(appeared))
        ratings = csr_matrix((train["score"], (train["key"], number[train["item"]])), shape=shape)
        people, items = als.fit_ratings(ratings, 32, 10, 0.05)
        items = np.vstack([items, np.zeros(33)])  # For items that are only in the test data.
        x, y = people[test["key"]], items[number[test["item"]]]
        expected = train["score"].mean() + x[:, 0] + y[:, 0] + (x[:, 1:] * y[:, 1:]).sum(axis=1)
        expected = expected.clip(train["score"].min(), train["score"].max())
        gaps.append(np.abs(expected - predicted["score"]).max())
    print(f"BiasedMF's largest difference: {max(gaps):.1e}\n")

    print("| model | RMSE | MAE | fit |")
    print("| --- | --- | --- | --- |")
    for label, result in (("`Bias`", ours["bias"]), ("`BiasedMF`", ours["mf"])):
        print(f"| {label} | {result['rmse']:.4f} | {result['mae']:.4f} | {result['fit_s']:.2f} s |")
    if max(gaps) > 1e-6:
        raise SystemExit(f"{name}: predictions differ")


def main() -> None:
    names = sys.argv[1:] or list(SOURCES)
    manifest = HERE / "rust/Cargo.toml"
    # release-plz bumps the crate's version but not this lock file, which belongs to a workspace of
    # its own. Catch up with the crate, and only the crate: everything else stays as locked.
    subprocess.run(
        ["cargo", "update", "--quiet", "--package", "recommend", "--manifest-path", manifest],
        check=True,
    )
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--quiet", "--manifest-path", manifest],
        check=True,
    )
    for name in names:
        bench(name)
        if name != "gowalla":
            bench_new_items(name)
        if name == "ml-1m":
            bench_next(name)
            bench_ratings(name)


if __name__ == "__main__":
    main()
