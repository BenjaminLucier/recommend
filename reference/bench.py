"""Checks ItemKNN, EASE and evaluate against implicit, NumPy and SciPy on real data, and times them.

Usage: uv run bench.py [ml-1m] [ml-20m] [gowalla]
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from prepare import SOURCES, prepare

HERE = Path(__file__).parent
K = 10
N_NEIGHBORS = 20
L2 = 500
# gowalla has far too many items for it.
EASE_DATASETS = ("ml-1m", "ml-20m")
RECORD = np.dtype([("key", "<u4"), ("item", "<u4"), ("score", "<f8")])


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


def expected_ease_scores(histories: csr_matrix, users: np.ndarray) -> np.ndarray:
    """Each user's K best EASE scores, with NumPy's inverse. Scores of 0 and below don't count."""
    gram = (histories.T @ histories).toarray()
    gram[np.diag_indices_from(gram)] += L2
    weights = np.linalg.inv(gram)
    weights /= -np.diag(weights).copy()
    np.fill_diagonal(weights, 0)
    table = np.zeros((histories.shape[0], K))
    for chunk in np.array_split(users, len(users) // 2000 + 1):
        own = histories[chunk]
        scores = own @ weights
        scores[own.nonzero()] = 0
        best = -np.sort(-np.partition(scores, -K, axis=1)[:, -K:], axis=1)
        table[chunk] = np.maximum(best, 0)
    return table


def check_model(
    path: Path, report: dict, expected: np.ndarray, relevant: csr_matrix
) -> tuple[float, float]:
    """The largest differences in the recommendations' scores, and in their recall and NDCG."""
    recommended = np.fromfile(path, RECORD)
    users = recommended["key"]
    score_gap = np.abs(top(users, recommended["score"], len(expected), K) - expected).max()
    starts = np.flatnonzero(np.diff(users, prepend=-1))
    ranks = np.arange(len(users)) - np.repeat(starts, np.diff(starts, append=len(users)))
    recall, ndcg = metrics(users, recommended["item"], ranks, relevant)
    return score_gap, max(abs(recall - report["recall"]), abs(ndcg - report["ndcg"]))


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
    gaps = [similarity_gap, *check_model(folder / "knn.bin", knn["report"], expected, relevant)]
    differ = max(gaps) > 1e-9

    rows, ranks = np.nonzero(theirs["items"] >= 0)
    implicit_recall, implicit_ndcg = metrics(
        theirs["users"][rows], theirs["items"][rows, ranks], ranks, relevant
    )
    results = [
        ("`Popularity`", knn["popularity"], None),
        ("`ItemKNN`", knn["report"], knn),
        ("implicit's kNN", {"recall": implicit_recall, "ndcg": implicit_ndcg}, implicit),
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
        gaps = check_model(folder / "ease.bin", ease["report"], expected, relevant)
        # Its weights are f32, so its scores are only that close.
        differ |= gaps[0] > 1e-5 or gaps[1] > 1e-9
        results.append(("`EASE`", ease["report"], ease))
        print("EASE's largest differences: score {:.1e}, metric {:.1e}".format(*gaps))

    print("\n| model | recall@10 | NDCG@10 | fit | recommend, per user | peak memory |")
    print("| --- | --- | --- | --- | --- | --- |")
    for label, scores, usage in results:
        cells = ["", "", ""]
        if usage:
            cells = [
                f"{usage['fit_s']:.2f} s",
                f"{usage['recommend_us']:.0f} µs",
                f"{usage['peak_mb']:,.0f} MB",
            ]
        print(f"| {label} | {scores['recall']:.4f} | {scores['ndcg']:.4f} | {' | '.join(cells)} |")

    if differ:
        raise SystemExit(f"{name}: results differ")


def main() -> None:
    names = sys.argv[1:] or list(SOURCES)
    manifest = HERE / "rust/Cargo.toml"
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--quiet", "--manifest-path", manifest],
        check=True,
    )
    for name in names:
        bench(name)


if __name__ == "__main__":
    main()
