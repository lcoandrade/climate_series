"""MSTL decomposition and linear regression of the trend component."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import linregress
from statsmodels.tsa.seasonal import MSTL, DecomposeResult


@dataclass
class TrendResult:
    decomposition: DecomposeResult
    slope_per_day: float
    intercept: float
    rvalue: float
    pvalue: float
    stderr: float
    begin: float          # fitted value on the first day
    end: float            # fitted value on the last day

    @property
    def variation(self) -> float:
        """Change of the fitted trend over the whole record, in the units of the variable."""
        return self.end - self.begin

    @property
    def tendency(self) -> str:
        return "increasing" if self.slope_per_day > 0 else "decreasing"


def decompose(series: pd.Series, periods: list[int], seasonal_deg: int = 2) -> TrendResult:
    """Run MSTL with the given seasonal periods and regress its trend on time.

    """
    res = MSTL(series, periods=periods, stl_kwargs={"seasonal_deg": seasonal_deg}).fit()
    y = res.trend.to_numpy()
    x = np.arange(len(y))
    fit = linregress(x=x, y=y)
    return TrendResult(
        decomposition=res,
        slope_per_day=fit.slope,
        intercept=fit.intercept,
        rvalue=fit.rvalue,
        pvalue=fit.pvalue,
        stderr=fit.stderr,
        begin=x[0] * fit.slope + fit.intercept,
        end=x[-1] * fit.slope + fit.intercept,
    )
