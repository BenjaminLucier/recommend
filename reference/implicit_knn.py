"""Fits implicit's CosineRecommender on a prepared dataset. Run by bench.py."""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from implicit.nearest_neighbours import CosineRecommender
from scipy.sparse import csr_matrix


def main(folder: Path, k: int, n_neighbors: int) -> None:
    train = np.unique(np.fromfile(folder / "train.bin", "<u4").reshape(-1, 2), axis=0)
    test = np.fromfile(folder / "test.bin", "<u4").reshape(-1, 2)
    shape = np.maximum(train.max(axis=0), test.max(axis=0)) + 1
    matrix = csr_matrix((np.ones(len(train)), (train[:, 0], train[:, 1])), shape=shape)

    # It converts its own input from COO to CSR, and warns about that.
    warnings.filterwarnings("ignore", message="Method expects CSR input")
    # implicit counts an item as its own neighbour, so it needs one more.
    model = CosineRecommender(K=n_neighbors + 1, num_threads=1)
    start = time.perf_counter()
    model.fit(matrix, show_progress=False)
    fit = time.perf_counter() - start
    assert model.similarity is not None

    users = np.intersect1d(test[:, 0], train[:, 0])
    histories = matrix[users]
    start = time.perf_counter()
    items, scores = model.recommend(users, histories, N=k)
    recommend = time.perf_counter() - start

    np.savez(
        folder / "implicit.npz",
        users=users,
        items=items,
        scores=scores,
        data=model.similarity.data,
        indices=model.similarity.indices,
        indptr=model.similarity.indptr,
    )
    print(json.dumps({"fit_s": fit, "recommend_us": recommend / len(users) * 1e6}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), *map(int, sys.argv[2:]))
