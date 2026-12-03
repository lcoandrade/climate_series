"""Maximal Lyapunov exponent (Rosenstein et al., 1993)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import nolds
import numpy as np


@dataclass
class LyapunovResult:
    min_tsep: list[int]        # minimum temporal separation used in each run (days)
    exponents: list[float]     # per day

    @property
    def summary(self) -> dict[str, float]:
        if not self.exponents:
            return {"lyap_max": float("nan"), "lyap_min": float("nan")}
        return {"lyap_max": max(self.exponents), "lyap_min": min(self.exponents)}


def lyapunov(x: np.ndarray, periods: list[int], include_mean_period: bool = False,
             fit: str = "poly") -> LyapunovResult:
    """MLE computed once for each period, used as ``min_tsep``.

    ``include_mean_period`` adds the mean of the periods as one more
    separation. It is False in the configuration of the article.

    A period is skipped, with a warning, when the series is too short for it
    (Rosenstein's method needs more than 2 * min_tsep trajectories). This
    never happens with the full 40-year records.
    """
    tseps = list(periods)
    if include_mean_period:
        tseps.append(int(np.mean(periods)))
    tseps.sort()
    data = list(np.asarray(x, dtype=float))
    used, exps = [], []
    for t in tseps:
        try:
            exps.append(nolds.lyap_r(data, min_tsep=t, fit=fit))
            used.append(t)
        except ValueError as exc:
            logging.getLogger(__name__).warning("Lyapunov skipped for min_tsep=%d: %s", t, exc)
    return LyapunovResult(min_tsep=used, exponents=exps)
