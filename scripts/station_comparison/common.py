"""Functions shared by the comparisons of NASA POWER with station records."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

RAW = Path(__file__).resolve().parents[2] / "data/raw"
YEARBOOKS = RAW / "inamhi_yearbooks"     # monthly means of the yearbooks, in the repository
DAILY = RAW / "inamhi_daily"             # written by prepare_inamhi_daily.py, ignored by git
POWER_ZARR = "nasa-power/merra2/temporal/power_merra2_daily_temporal_lst.zarr"
HAC_LAGS = 12


def fit(series: pd.Series, first: int, last: int, step: int | None = None,
        min_coverage: float = 0.0, min_side: int = 0) -> tuple[int, float, float]:
    """Trend (per decade), or change of the mean in January of ``step``, of the monthly anomalies.

    Least squares with Newey-West errors (12 lags), which tend to be too
    small in short autocorrelated series. Returns the number of months, the
    estimate and its p-value, which are NaN when fewer than ``min_coverage``
    of the months are available, or fewer than ``min_side`` months on one
    side of the step.
    """
    s = series.dropna()
    s = s[(s.index.year >= first) & (s.index.year <= last)]
    after = s.index.year >= step if step else None
    if len(s) < max(3, min_coverage * 12 * (last - first + 1)) or (
            step and min(after.sum(), (~after).sum()) < max(1, min_side)):
        return len(s), np.nan, np.nan
    anomaly = s - s.groupby(s.index.month).transform("mean")
    decades = (s.index.year + (s.index.month - 0.5) / 12).to_numpy() / 10
    x = after.astype(float) if step else decades - decades.mean()
    r = sm.OLS(anomaly.to_numpy(), sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    return len(s), r.params[1], r.pvalues[1]


def monthly_index(year, month) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime({"year": year, "month": month, "day": 1}))


def power_daily(latitude: slice | float, longitude: slice | float):
    """Daily POWER T2M, 1984-2023, from the public NASA bucket (no credentials needed).

    Slices give a box; numbers give the cell that contains the point.
    """
    import s3fs
    import xarray as xr
    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-west-2"})
    t2m = xr.open_zarr(fs.get_mapper(POWER_ZARR), consolidated=True).T2M
    method = None if isinstance(latitude, slice) else "nearest"
    return t2m.sel(lat=latitude, lon=longitude, method=method).sel(time=slice("1984-01-01", "2023-12-31")).load()
