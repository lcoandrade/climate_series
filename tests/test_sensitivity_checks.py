"""Checks of the sensitivity analyses."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import toeplitz

from climate_series.trends import D_MAX, H_MAX, _gls, arfima_acf, fgn_acf, fgn_trend, trend_tests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sensitivity_checks import innovations, moisture, monthly_anomalies  # noqa: E402

from climate_series.io import load_variable  # noqa: E402
from climate_series.trends import ar1_trend, arfima_trend  # noqa: E402


def test_innovations_of_the_true_model_are_white():
    n, decades = 480, np.arange(480) / 120
    white = np.random.default_rng(0).normal(size=n)
    noise = np.linalg.cholesky(toeplitz(arfima_acf(n, 0.4, 0.3))) @ white
    fit = {"params": (0.4, 0.3), "slope": 0.5}
    e = innovations(noise + 0.5 * (decades - decades.mean()), decades, fit)
    assert np.corrcoef(e, white)[0, 1] > 0.99
    assert abs(np.corrcoef(e[1:], e[:-1])[0, 1]) < 0.1
    ar1 = innovations(noise, decades, {"params": (0.4,), "slope": 0.0})
    assert np.corrcoef(ar1[1:], ar1[:-1])[0, 1] > 0.1


def test_anomalies_are_those_of_the_trend_tests():
    series = load_variable(ROOT / "data/raw/quito.csv", "T2M").T2M
    y, decades = monthly_anomalies(series)
    expected = trend_tests(series)
    assert len(y) == 480 and abs(y.mean()) < 1e-10
    assert np.isclose(ar1_trend(y, decades)["slope"], expected["trend_short_decade"])
    assert np.isclose(arfima_trend(y, decades)["slope"], expected["trend_long_decade"])


def test_arfima_fit_finds_the_largest_likelihood():
    """The likelihood of these cells has two maxima. In the first the best d is 0, in the second its limit."""
    for station, d in (("la_libertad", 0), ("ibarra", D_MAX)):
        y, decades = monthly_anomalies(load_variable(ROOT / f"data/raw/{station}.csv", "T2M").T2M)
        X = np.column_stack([np.ones(len(y)), decades - decades.mean()])
        found = arfima_trend(y, decades)["params"]
        grid = [_gls(y, X, arfima_acf(len(y), a, b))[0]
                for a in np.arange(-0.4, 0.97, 0.1) for b in (0, 0.1, 0.2, 0.3, 0.4, D_MAX)]
        assert abs(found[1] - d) < 0.005
        assert _gls(y, X, arfima_acf(len(y), *found))[0] > max(grid) - 1e-6


def test_fgn_fit_does_not_stop_at_the_limit():
    """The likelihood of Ibarra is almost flat between its maximum, H = 0.973, and the limit, 0.995."""
    y, decades = monthly_anomalies(load_variable(ROOT / "data/raw/ibarra.csv", "T2M").T2M)
    X = np.column_stack([np.ones(len(y)), decades - decades.mean()])
    fit = fgn_trend(y, decades)
    grid = [_gls(y, X, fgn_acf(len(y), h))[0] for h in np.append(np.arange(0.9, 0.995, 0.005), H_MAX)]
    assert abs(fit["params"][0] - 0.973) < 0.001 and abs(fit["p"] - 0.0325) < 0.001
    assert _gls(y, X, fgn_acf(len(y), *fit["params"]))[0] > max(grid)


def test_moisture_means():
    table = pd.DataFrame(moisture(ROOT / "data/raw/puyo.csv")).set_index("variable")
    t = load_variable(ROOT / "data/raw/puyo.csv", "T2M").T2M
    annual = t.groupby(t.index.year).mean()
    assert np.isclose(table.mean_2003_2007["T2M"], annual.loc[2003:2007].mean())
    assert np.isclose(table.mean_2009_2013["T2M"], annual.loc[2009:2013].mean())
    assert np.isclose(table.correlation_with_t2m["T2M"], 1)
