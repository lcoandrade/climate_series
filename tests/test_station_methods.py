"""Checks of the methods applied to the station series, which have gaps, on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/station_comparison")]
from station_methods import fill, fit_ar_gaps, gap_anomalies, spectrum_rows, whole_years  # noqa: E402

from climate_series.trends import ar1_trend, arfima_trend  # noqa: E402

MONTHS = pd.date_range("1994-01-01", "2021-12-01", freq="MS")


def noise(n, phi, seed=0):
    return lfilter([1], [1, -phi], np.random.default_rng(seed).normal(0, 0.3, n + 200))[200:]


def test_trend_without_gaps_does_not_change_with_positions():
    n = 240
    decades = np.arange(n) / 120
    y = noise(n, 0.6) + 0.5 * decades
    for f in (ar1_trend, arfima_trend):
        a, b = f(y, decades), f(y, decades, at=np.arange(n))
        assert a["slope"] == pytest.approx(b["slope"]) and a["se"] == pytest.approx(b["se"])


def test_trend_with_gaps_recovers_the_noise():
    n = 3000
    y = noise(n, 0.7)
    at = np.sort(np.random.default_rng(1).choice(n, 700, replace=False))
    r = ar1_trend(y[at], at / 120, at=at)
    assert r["params"][0] == pytest.approx(0.7, abs=0.08)


def test_autoregression_ignores_the_gaps():
    x = noise(20000, 0.7)
    x[np.random.default_rng(1).choice(len(x), 1000, replace=False)] = np.nan
    c, e = fit_ar_gaps(x, 5)
    assert c[0] == pytest.approx(0.7, abs=0.03) and abs(c[1:]).max(initial=0) < 0.05 and e.std() == pytest.approx(0.3, abs=0.01)


def test_gaps_keep_cycle_and_trend_out_of_the_anomalies():
    t = np.arange(len(MONTHS))
    x = (0.01 * t + 2 * np.cos(2 * np.pi * t / 12))[:, None]
    ok = np.ones(len(t), bool)
    ok[[0, 50, 51, 52, 200]] = False
    assert abs(gap_anomalies(x, ok)).max() < 1e-9
    s = pd.Series(x[:, 0], MONTHS)
    assert np.allclose(fill(s.where(ok), 5, 12), s)


def test_spectrum_finds_the_cycles():
    t = np.arange(len(MONTHS))
    x = np.cos(2 * np.pi * (t + 0.5 - 2.5) / 12) + 0.8 * np.cos(2 * np.pi * t / 48) + noise(len(t), 0.3)
    s = pd.Series(x, MONTHS)
    s.iloc[100:104] = np.nan
    assert whole_years(s.where(s.index < "2021-03")).index[-1].year == 2020
    for r in spectrum_rows(s, {}, 200):
        assert r["annual_peak_month"] == pytest.approx(3, abs=0.2) and r["annual_amplitude"] == pytest.approx(1, abs=0.1)
        assert r["p_annual"] < 0.001 and r["p_semiannual"] > 0.01
        assert r["top_period_years"] == pytest.approx(4) and r["p_top_any"] < 0.05
