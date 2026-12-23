"""Checks of the methods added in the revision: memory without the annual cycle,
trend significance, distinct grid cells and map."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import toeplitz

from climate_series.map import cell_center, station_map
from climate_series.memory import long_term_memory, remove_cycle_and_trend
from climate_series.pipeline import SUMMARY_COLUMNS, summarize
from climate_series.stations import grid_cell
from climate_series.trends import (ar1_trend, arfima_acf, arfima_trend, complete_years, fgn_acf, fgn_trend,
                                   trend_tests)

ROOT = Path(__file__).resolve().parents[1]
MONTHS = np.arange(480) / 120     # 40 years, in decades


def simulate(acf, seed):
    # numpy, because scipy.linalg.cholesky may leave the upper triangle filled
    return np.linalg.cholesky(toeplitz(acf)) @ np.random.default_rng(seed).normal(size=len(acf))


def test_cycle_and_trend_do_not_change_memory():
    noise = np.random.default_rng(0).normal(size=14_611)
    t = np.arange(len(noise))
    x = noise + 3 * np.sin(2 * np.pi * t / 365.2425) + 1e-4 * t
    clean = remove_cycle_and_trend(x, t)
    assert np.std(clean - noise) < 0.05
    alpha = long_term_memory(clean, 3, "RANSAC", seed=0).alpha_dfa
    assert 0.45 < np.mean(alpha) < 0.6


def test_autocovariances():
    np.testing.assert_allclose(arfima_acf(5, 0.7, 0), 0.7 ** np.arange(5) / (1 - 0.49), rtol=1e-8)
    fractional = arfima_acf(3, 0, 0.3)
    assert fractional[1] / fractional[0] == pytest.approx(0.3 / 0.7)
    # numerical integration of the spectral density
    np.testing.assert_allclose(arfima_acf(51, 0.1, 0.4)[[0, 1, 5, 50]],
                               [2.396692, 1.752801, 1.244740, 0.784646], rtol=1e-5)
    np.testing.assert_allclose(fgn_acf(4, 0.5), [1, 0, 0, 0], atol=1e-12)


def test_false_positive_rate_and_recovery_of_the_trend():
    acf = arfima_acf(480, 0.7, 0)
    noise = [simulate(acf, s) for s in range(60)]
    assert np.mean([arfima_trend(y, MONTHS)["p"] < 0.05 for y in noise]) < 0.17
    assert np.mean([ar1_trend(y, MONTHS)["p"] < 0.05 for y in noise]) < 0.17
    slopes = [arfima_trend(y + 0.5 * MONTHS, MONTHS)["slope"] for y in noise[:20]]
    assert np.mean(slopes) == pytest.approx(0.5, abs=0.2)


def test_long_memory_widens_the_uncertainty():
    y = simulate(arfima_acf(480, 0.1, 0.4), 1)
    white = np.random.default_rng(1).normal(size=480) * y.std()
    assert arfima_trend(y, MONTHS)["se"] > 2 * arfima_trend(white, MONTHS)["se"]
    assert fgn_trend(y, MONTHS)["se"] > 2 * fgn_trend(white, MONTHS)["se"]


def test_trend_tests_use_complete_years_only():
    days = pd.date_range("1984-01-01", "2024-01-01")
    rng = np.random.default_rng(2)
    s = pd.Series(0.3 * (days.year - 1984) / 10 + rng.normal(0, 0.5, len(days)), index=days)
    s.iloc[-1] = 1000                                      # single day of 2024
    assert complete_years(s).index.year.max() == 2023
    r = trend_tests(s)
    assert r["trend_decade"] == pytest.approx(0.3, abs=0.03)
    assert r["trend_sen"] == pytest.approx(0.3, abs=0.03)
    assert r["trend_long_decade"] == pytest.approx(0.3, abs=0.03)
    assert max(r["trend_p_short"], r["trend_p_long"], r["trend_p_fgn"]) < 0.001
    assert all(np.isnan(v) for v in trend_tests(s.loc[:"1990"]).values())


def test_summary_counts_a_shared_cell_once():
    report = pd.DataFrame({"grid_cell": ["a", "a", "b"], **{c: [1.0, 1.0, 4.0] for c in SUMMARY_COLUMNS}})
    assert summarize(report).loc["mean", "trend_decade"] == 2.5


def test_map_is_drawn_and_cells_contain_their_points(tmp_path):
    table = pd.read_csv(ROOT / "data/stations.csv")
    assert table.grid_cell.nunique() == 21
    for s in table.itertuples():
        lat, lon = cell_center(s.grid_cell, 0.5, 0.625)
        assert abs(s.latitude - lat) <= 0.25 and abs(s.longitude - lon) <= 0.3125
        assert grid_cell(lat, lon, 0.5, 0.625) == s.grid_cell
    station_map(ROOT / "data/stations.csv", ROOT / "data/map/countries.geojson", 0.5, 0.625,
                tmp_path / "map.pdf")
    assert (tmp_path / "map.pdf").stat().st_size > 5000
