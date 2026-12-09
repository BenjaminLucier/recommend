"""ALS and BiasedMF again in NumPy, to check the crate's. Slow, and the same start to finish."""

import numpy as np
from scipy.sparse import csr_matrix


def starting_factors(n_rows: int, n_factors: int, seed: int) -> np.ndarray:
    """SplitMix64's top 32 bits, as -1 to 1, scaled by 0.1 / sqrt(n_factors)."""
    with np.errstate(over="ignore"):
        steps = np.arange(1, n_rows * n_factors + 1, dtype=np.uint64)
        bits = np.uint64(seed) + steps * np.uint64(0x9E3779B97F4A7C15)
        bits = (bits ^ (bits >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        bits = (bits ^ (bits >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        bits ^= bits >> np.uint64(31)
    unit = (bits >> np.uint64(32)).astype(np.float64) / (2**32 - 1) * 2 - 1
    return unit.reshape(n_rows, n_factors) * 0.1 / np.sqrt(n_factors)


def solve(chosen: csr_matrix, other: np.ndarray, l2: float, unobserved: float) -> np.ndarray:
    """The best factors for each row of `chosen`, given the other side's. Its values are how much
    each choice counts."""
    shared = unobserved * other.T @ other
    factors = np.zeros((chosen.shape[0], other.shape[1]))
    for row in np.flatnonzero(np.diff(chosen.indptr)):
        span = slice(chosen.indptr[row], chosen.indptr[row + 1])
        own, confidence = other[chosen.indices[span]], chosen.data[span]
        penalty = l2 * (confidence.sum() + unobserved * len(other)) * np.eye(other.shape[1])
        gram = own.T @ (confidence[:, None] * own)
        factors[row] = np.linalg.solve(gram + shared + penalty, confidence @ own)
    return factors


def fit(
    histories: csr_matrix, n_factors: int, n_iterations: int, l2: float, unobserved: float
) -> np.ndarray:
    """The items' factors, from a seed of 0."""
    by_item = histories.T.tocsr()
    items = starting_factors(histories.shape[1], n_factors, 0)
    for _ in range(n_iterations):
        items = solve(by_item, solve(histories, items, l2, unobserved), l2, unobserved)
    return items


def solve_ratings(ratings: csr_matrix, other: np.ndarray, mean: float, l2: float) -> np.ndarray:
    """The best bias and factors for each row of `ratings`, given the other side's."""
    rows = np.zeros((ratings.shape[0], other.shape[1]))
    for row in np.flatnonzero(np.diff(ratings.indptr)):
        span = slice(ratings.indptr[row], ratings.indptr[row + 1])
        own = other[ratings.indices[span]]
        left = ratings.data[span] - mean - own[:, 0]
        own = np.column_stack([np.ones(len(own)), own[:, 1:]])
        penalty = np.full(own.shape[1], l2 * (len(own) + 50))
        penalty[0] = 5
        rows[row] = np.linalg.solve(own.T @ own + np.diag(penalty), own.T @ left)
    return rows


def fit_ratings(
    ratings: csr_matrix, n_factors: int, n_iterations: int, l2: float
) -> tuple[np.ndarray, np.ndarray]:
    """The people's and items' biases and factors, from a seed of 0."""
    by_item = ratings.T.tocsr()
    mean = ratings.data.mean()
    start = starting_factors(ratings.shape[1], n_factors, 0)
    items = np.column_stack([np.zeros(len(start)), start])
    for _ in range(n_iterations):
        items = solve_ratings(by_item, solve_ratings(ratings, items, mean, l2), mean, l2)
    return solve_ratings(ratings, items, mean, l2), items


def guess_factors(known: np.ndarray, factors: np.ndarray, new: np.ndarray) -> np.ndarray:
    """New items' factors from their tags. `known` and `new` have a row per item, 1 for each tag."""
    known, new = (np.column_stack([tags, np.ones(len(tags))]) for tags in (known, new))
    gram = known.T @ known + 10 * np.eye(known.shape[1])
    return new @ np.linalg.solve(gram, known.T @ factors)
