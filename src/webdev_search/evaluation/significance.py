"""Paired randomization test: is the difference between two systems larger than chance?"""

from collections.abc import Sequence

import numpy as np

from webdev_search.evaluation.environment import SEED


def paired_randomization_test(
    differences: Sequence[float], permutations: int = 10_000, seed: int = SEED
) -> float:
    """Two-sided p-value for per-query score differences, by flipping their signs at random."""
    values = np.asarray(differences, dtype=float)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(permutations, len(values)))
    extreme = int((np.abs(signs @ values) >= abs(values.sum()) - 1e-12).sum())
    return (extreme + 1) / (permutations + 1)
