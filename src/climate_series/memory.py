"""Long-term memory: Hurst R/S exponent and DFA alpha."""
from __future__ import annotations

from dataclasses import dataclass

import nolds
import numpy as np


@dataclass
class MemoryResult:
    levels: np.ndarray
    hurst_rs: list[float]
    alpha_dfa: list[float]

    @property
    def summary(self) -> dict[str, float]:
        return {
            "hurst_rs_max": max(self.hurst_rs),
            "hurst_rs_min": min(self.hurst_rs),
            "alpha_dfa_max": max(self.alpha_dfa),
            "alpha_dfa_min": min(self.alpha_dfa),
        }


def subseries_sizes(n: int, min_level: int = 3) -> tuple[np.ndarray, list[np.ndarray]]:
    """Subseries sizes of Equation (3) of the manuscript.

    k_max = int(log2(N / 2)). For each level i in [min_level, k_max), the
    sizes are 2**j for j in [k_max - i, k_max].
    """
    k_max = int(np.log2(n / 2))
    levels = np.arange(min_level, k_max)
    return levels, [2 ** np.arange(k_max - i, k_max + 1) for i in levels]


def long_term_memory(x: np.ndarray, min_level: int = 3, dfa_fit_exp: str = "RANSAC",
                     seed: int | None = None, rs_fit: str = "poly") -> MemoryResult:
    """Hurst R/S and DFA for every subdivision level (``compute_ltm``).

    nolds fits the DFA exponent with scikit-learn's RANSAC, which draws
    random samples from NumPy's global generator. ``seed`` resets that
    generator before each call so that the results are reproducible.

    ``rs_fit`` is the fitting mode of the R/S exponent. The values in the
    manuscript (Table 2, Figure 4) are reproduced with "poly". Recent nolds
    versions default to "RANSAC", which gives different maxima.
    """
    x = np.asarray(x, dtype=float)
    levels, sizes = subseries_sizes(len(x), min_level)
    rs = [nolds.hurst_rs(x, nvals=s, fit=rs_fit) for s in sizes]
    dfa = []
    for s in sizes:
        if seed is not None:
            np.random.seed(seed)
        dfa.append(nolds.dfa(x, nvals=s, fit_trend="poly", fit_exp=dfa_fit_exp))
    return MemoryResult(levels=levels, hurst_rs=rs, alpha_dfa=dfa)
