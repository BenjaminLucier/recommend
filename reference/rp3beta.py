"""RP3beta again in SciPy, to check the crate's."""

import numpy as np
from scipy.sparse import csr_matrix, diags


def similarities(histories: csr_matrix, alpha: float, beta: float) -> csr_matrix:
    """Every pair of items' similarity: a two-step walk's chance, each step to the power alpha,
    divided by the second item's popularity to the power beta. Not an item with itself."""
    binary = (histories > 0).astype(np.float64)
    n_items = np.asarray(binary.sum(axis=1)).ravel()
    n_users = np.asarray(binary.sum(axis=0)).ravel()
    with np.errstate(divide="ignore"):
        to_items = diags(np.where(n_items > 0, n_items, 1) ** -alpha) @ binary
        to_users = diags(np.where(n_users > 0, n_users, 1) ** -alpha) @ binary.T
        held_back = np.where(n_users > 0, n_users, 1) ** -beta
    walk = (to_users @ to_items @ diags(held_back)).tocsr()
    walk.setdiag(0)
    walk.eliminate_zeros()
    return walk


def main() -> None:
    """The scores in the crate's tests."""
    users = [0, 0, 1, 1, 2, 2, 3, 4, 4]
    items = [0, 1, 1, 0, 0, 2, 0, 1, 2]
    histories = csr_matrix((np.ones(len(users)), (users, items)), shape=(5, 3))
    walk = similarities(histories, 1.0, 0.5).toarray()
    for history in ([0], [2], [0, 1]):
        scores = walk[history].sum(axis=0)
        print(history, {i: round(float(s), 6) for i, s in enumerate(scores) if i not in history})


if __name__ == "__main__":
    main()
