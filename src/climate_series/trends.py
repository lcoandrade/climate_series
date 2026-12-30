"""Significance of linear trends under short and long memory.

Ordinary least squares assumes independent residuals. Air temperature is
autocorrelated, so its standard errors are too small and trends look more
significant than they are. The trend is tested by generalized least squares
on the monthly anomalies of complete calendar years, with the noise fitted
by restricted maximum likelihood (REML) under three models:

- short memory: AR(1);
- long memory: ARFIMA(1, d, 0), which has AR(1) as the case d = 0;
- fractional Gaussian noise, as a sensitivity check.

The ARFIMA likelihood can have two maxima, one with d close to 0 and the other
with d close to its limit, so the fit starts from 12 points. In Telembi
the two are almost equal (log-likelihoods 523.81 with d = 0 and 523.85 with
d = 0.495): the trend is significant in both, but the standard error is 0.07
degC per decade in the first and 0.16 in the second, which is the one reported.

Newey-West errors on the 40 annual means are not used: on simulated
trendless AR(1) series they reject about 15% of the time at the 5% level.

The ordinary and the Theil-Sen slopes of the annual means are also given.
Slopes are in units of the variable per decade.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import cho_factor, cho_solve, toeplitz
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln

log = logging.getLogger(__name__)

D_MAX = 0.495      # d = 0.5 is the limit of stationarity
H_MAX = 0.995


def complete_years(series: pd.Series, min_days: int = 360) -> pd.Series:
    """Only the calendar years with at least ``min_days`` values."""
    count = series.groupby(series.index.year).transform("count")
    return series[count >= min_days]


def arfima_acf(n: int, phi: float, d: float) -> np.ndarray:
    """Autocovariance of ARFIMA(1, d, 0) with unit innovation variance, lags 0 to n-1.

    The exact autocovariance of fractional noise is convolved with that of
    an AR(1) process.
    """
    cut = int(np.log(1e-10) / np.log(max(abs(phi), 1e-3))) + 1
    lags = np.arange(n + cut + 1)
    if d < 1e-8:
        g = np.zeros(len(lags))
        g[0] = 1.0
    else:
        g = np.exp(gammaln(1 - 2 * d) - gammaln(1 - d) - gammaln(d)
                   + gammaln(lags + d) - gammaln(lags + 1 - d))
    ar = phi ** np.abs(np.arange(-cut, cut + 1)) / (1 - phi ** 2)
    conv = np.convolve(np.concatenate([g[::-1], g[1:]]), ar, "valid")
    mid = len(conv) // 2
    return conv[mid:mid + n]


def fgn_acf(n: int, hurst: float) -> np.ndarray:
    """Autocovariance of fractional Gaussian noise with unit variance, lags 0 to n-1."""
    k, h2 = np.arange(n, dtype=float), 2 * hurst
    return 0.5 * (np.abs(k + 1) ** h2 - 2 * k ** h2 + np.abs(k - 1) ** h2)


def _gls(y: np.ndarray, X: np.ndarray, acf: np.ndarray,
         at: np.ndarray | None = None) -> tuple[float, float, float]:
    """REML log-likelihood, slope and standard error for a noise autocovariance.

    ``at`` has the position in time of each value, for series with gaps. The
    likelihood is still exact, because only the observed values enter it.
    """
    chol = cho_factor(toeplitz(acf) if at is None else acf[np.abs(np.subtract.outer(at, at))], lower=True)
    info = X.T @ cho_solve(chol, X)
    beta = np.linalg.solve(info, X.T @ cho_solve(chol, y))
    res = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = res @ cho_solve(chol, res) / dof
    loglik = -0.5 * (dof * np.log(s2) + 2 * np.log(np.diag(chol[0])).sum()
                     + np.linalg.slogdet(info)[1])
    return loglik, beta[1], np.sqrt(s2 * np.linalg.inv(info)[1, 1])


def gls_trend(y: np.ndarray, decades: np.ndarray, acf: Callable[..., np.ndarray],
              starts: list[list[list[float]]], bounds: list[tuple[float, float]],
              covariates: Sequence[np.ndarray] = (), at: np.ndarray | None = None) -> dict:
    """Trend with correlated noise. The noise parameters are estimated by REML.

    ``starts`` has groups of starting points. The likelihood is maximized from
    the best point of each group, and the largest maximum is used.
    ``covariates`` are other terms of the regression, such as steps. ``at`` has
    the position in time of each value (integers from 0) if there are gaps.
    """
    n = len(y) if at is None else int(at.max()) + 1
    X = np.column_stack([np.ones(len(y)), decades - decades.mean(), *covariates])

    def cost(q):
        try:
            return -_gls(y, X, acf(n, *q), at)[0]
        except np.linalg.LinAlgError:
            return 1e10

    fits = [minimize(cost, min(group, key=cost), bounds=bounds, method="L-BFGS-B") for group in starts]
    params = min(fits, key=lambda f: f.fun).x
    _, slope, se = _gls(y, X, acf(n, *params), at)
    return {"slope": slope, "se": se, "p": 2 * stats.norm.sf(abs(slope / se)), "params": params}


def ar1_trend(y: np.ndarray, decades: np.ndarray, covariates: Sequence[np.ndarray] = (),
              at: np.ndarray | None = None) -> dict:
    return gls_trend(y, decades, lambda n, phi: arfima_acf(n, phi, 0.0), [[[0.6]]], [(0.0, 0.99)], covariates, at)


def arfima_trend(y: np.ndarray, decades: np.ndarray, covariates: Sequence[np.ndarray] = (),
                 at: np.ndarray | None = None) -> dict:
    starts = [[[phi, d] for phi in (0.0, 0.3, 0.6, 0.8)] for d in (0.0, 0.25, D_MAX)]
    return gls_trend(y, decades, arfima_acf, starts, [(-0.5, 0.98), (0.0, D_MAX)], covariates, at)


def fgn_trend(y: np.ndarray, decades: np.ndarray) -> dict:
    """Trend with fractional Gaussian noise.

    The likelihood is almost flat in H near its limit, where a gradient search
    can stop at the limit, depending on the machine. H is therefore searched on
    a grid and refined between the neighbors of the best point.
    """
    X = np.column_stack([np.ones(len(y)), decades - decades.mean()])

    def cost(h):
        return -_gls(y, X, fgn_acf(len(y), h))[0]

    grid = np.append(np.arange(0.5, 0.985, 0.02), H_MAX)
    values = [cost(h) for h in grid]
    k = int(np.argmin(values))
    fit = minimize_scalar(cost, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
                          method="bounded", options={"xatol": 1e-6})
    hurst = fit.x if fit.fun < values[k] else grid[k]
    _, slope, se = _gls(y, X, fgn_acf(len(y), hurst))
    return {"slope": slope, "se": se, "p": 2 * stats.norm.sf(abs(slope / se)), "params": np.array([hurst])}


COLUMNS = ["trend_decade", "trend_sen",
           "trend_short_decade", "trend_short_ci_low", "trend_short_ci_high", "trend_p_short",
           "noise_ar1_phi",
           "trend_long_decade", "trend_long_ci_low", "trend_long_ci_high", "trend_p_long",
           "noise_phi", "noise_d", "trend_p_fgn", "noise_fgn_h"]


def trend_tests(series: pd.Series, min_years: int = 20) -> dict[str, float]:
    """All trend estimates and p-values of a daily series.

    Returns NaN, with a warning, when there are fewer than ``min_years``
    complete years.
    """
    s = complete_years(series)
    annual = s.groupby(s.index.year).mean()
    if len(annual) < min_years:
        log.warning("Trend tests skipped: %d complete years, at least %d needed",
                    len(annual), min_years)
        return dict.fromkeys(COLUMNS, float("nan"))

    years = annual.index.to_numpy(dtype=float) / 10
    monthly = s.groupby([s.index.year, s.index.month]).mean()
    year, month = (monthly.index.get_level_values(i).to_numpy() for i in (0, 1))
    anomaly = (monthly - monthly.groupby(month).transform("mean")).to_numpy()
    decades = (year + (month - 0.5) / 12) / 10
    if len(monthly) != 12 * (year.max() - year.min() + 1):
        raise ValueError("The trend tests need a monthly series without gaps")
    short, long, fgn = (f(anomaly, decades) for f in (ar1_trend, arfima_trend, fgn_trend))
    z = stats.norm.ppf(0.975)
    values = [np.polyfit(years - years.mean(), annual.to_numpy(), 1)[0],
              stats.theilslopes(annual.to_numpy(), years)[0]]
    for fit in (short, long):
        values += [fit["slope"], fit["slope"] - z * fit["se"], fit["slope"] + z * fit["se"],
                   fit["p"], *fit["params"]]
    values += [fgn["p"], fgn["params"][0]]
    return dict(zip(COLUMNS, map(float, values)))
