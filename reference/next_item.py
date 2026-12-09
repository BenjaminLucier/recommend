"""NextItem written again in NumPy, to check the crate's. It builds every example, so it is slow."""

import math

import numpy as np
from scipy.sparse import csr_matrix


def window(decay: float) -> int:
    return max(1, math.ceil(5 * decay))


def fit(histories: list[np.ndarray], n_items: int, l2: float, decay: float) -> np.ndarray:
    """The weights from each item, a row, to every item."""
    ratio, size = math.exp(-1 / decay), window(decay)
    rows, columns, values, chosen = [], [], [], []
    for history in histories:
        for step in range(1, len(history)):
            before = history[max(0, step - size) : step][::-1]
            rows += [len(chosen)] * len(before)
            columns += before.tolist()
            values += (ratio ** np.arange(len(before))).tolist()
            chosen.append(history[step])
    shape = (len(chosen), n_items)
    weighted = csr_matrix((values, (rows, columns)), shape=shape)
    targets = csr_matrix((np.ones(len(chosen)), (np.arange(len(chosen)), chosen)), shape=shape)
    gram = (weighted.T @ weighted).toarray() + l2 * np.eye(n_items)
    return np.linalg.solve(gram, (weighted.T @ targets).toarray())


def scores(weights: np.ndarray, history: np.ndarray, decay: float) -> np.ndarray:
    """Every item's score for a history, oldest first, with the history's own items at 0."""
    recent = history[::-1][: window(decay)]
    result = (math.exp(-1 / decay) ** np.arange(len(recent))) @ weights[recent]
    result[history] = 0
    return result
