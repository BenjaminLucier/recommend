"""ALS written again in NumPy, to check the crate's. Slow, and the same from start to finish."""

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
    """The best factors for each row of `chosen`, given the other side's."""
    shared = unobserved * other.T @ other
    factors = np.zeros((chosen.shape[0], other.shape[1]))
    for row in np.flatnonzero(np.diff(chosen.indptr)):
        own = other[chosen.indices[chosen.indptr[row] : chosen.indptr[row + 1]]]
        penalty = l2 * (len(own) + unobserved * len(other)) * np.eye(other.shape[1])
        factors[row] = np.linalg.solve(own.T @ own + shared + penalty, own.sum(axis=0))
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
