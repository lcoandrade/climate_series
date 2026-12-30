"""Checks of the extension with the daily data of INAMHI, on synthetic series."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/station_comparison")]
from compare_inamhi_daily import MONTHS, annual_means, compare, join, monthly_means, yearbook_means  # noqa: E402
from prepare_inamhi_daily import prepare, read_daily  # noqa: E402


def test_reading_of_the_daily_file():
    header = "ANIO DIA" + "".join(f"{d:9d}" for d in range(1, 32)) + " Datos Mes"
    row = "2001   2" + f"{10.5:9.1f}" + " " * 9 + f"{11.0:9.1f}" + " " * 9 * 28 + "    2   28"
    site = ["NOMBRE:  TEST SITE        CODIGO:  M9999    ",
            "PERIODO: 2000 - 2024 LATITUD: 0G 30' 0.00\" S     LONGITUD: 78G 15' 0.00\"W ELEVACION:       2500.00"]
    lines = ["Temperatura Media Diaria de 3 Observaciones (°C)      22/04/2024", *site, header, row,
             "Humedad Relativa Media Diaria (%)      22/04/2024", *site, header, row]
    daily, stations = read_daily(lines)
    assert daily.value.tolist() == [10.5, 11.0] and daily.date.dt.day.tolist() == [1, 3]
    assert stations.loc["M9999", ["latitude", "longitude", "elevation"]].tolist() == [-0.5, -78.25, 2500]


def test_preparation_drops_gross_errors():
    lines = ["NOMBRE:  TEST SITE        CODIGO:  M9999    ",
             "PERIODO: 2000 - 2024 LATITUD: 0G 30' 0.00\" S     LONGITUD: 78G 15' 0.00\"W ELEVACION:       2500.00"]
    lines = ["Temperatura Media Diaria de 3 Observaciones (°C)      22/04/2024", *lines,
             "ANIO DIA" + "".join(f"{d:9d}" for d in range(1, 32)) + " Datos Mes",
             "2001   1" + "".join(f"{99.0 if d == 4 else 12.0:9.1f}" for d in range(1, 32)) + "   31   31"]
    daily, stations = prepare(lines)
    assert len(daily) == 30 and (daily.tmean == 12).all() and stations.n_days.tolist() == [30]


def test_monthly_means_need_days():
    dates = pd.date_range("2001-01-01", "2003-02-10")
    means = monthly_means(pd.DataFrame({"code": "M9999", "date": dates, "tmean": 12.0}))["M9999"]
    assert means["2001-01-01"] == 12 and np.isnan(means["2003-02-01"])


def test_join_uses_the_yearbooks_only_before_2000():
    months = pd.date_range("1994-01-01", "2013-12-01", freq="MS")
    yearbooks = yearbook_means(pd.DataFrame({"code": "M999", "year": months.year, "month": months.month, "tmean": 1.0}))
    daily = pd.DataFrame({"M0999": 2.0}, index=pd.date_range("2000-01-01", "2022-12-01", freq="MS"))
    joined = join(daily, yearbooks)["M0999"]
    assert (joined[:"1999-12"] == 1).all() and (joined["2000-01":] == 2).all() and joined.index.equals(MONTHS)


def test_known_trends_with_and_without_the_index():
    rng = np.random.default_rng(0)
    months = pd.date_range("1993-01-01", MONTHS[-1], freq="MS")     # the lags need the ONI before 1994
    oni = pd.Series(np.sin(np.arange(len(months)) / 7), months)
    decades = np.arange(len(MONTHS)) / 120
    cycle = 2 * np.sin(2 * np.pi * MONTHS.month / 12)
    signal = 0.5 * oni.shift(2).reindex(MONTHS).to_numpy() + cycle
    series = pd.DataFrame({"A": 0.1 * decades + signal + rng.normal(0, 0.2, len(MONTHS)), "B": np.nan}, MONTHS)
    power = pd.DataFrame({"A": 0.3 * decades + signal, "B": 0.0}, MONTHS)
    stations = pd.DataFrame({"station": "x", "latitude": 0.0, "longitude": -78.5, "elevation": 2800.0}, ["A", "B"])
    table = compare(series, power, stations, oni)
    assert table.code.tolist() == ["A"]          # B has no data
    r = table.iloc[0]
    assert r.enso21_e == pytest.approx(0.1, abs=0.04) and r.enso21_p == pytest.approx(0.3, abs=0.02)
    assert r.tr21_dif == pytest.approx(-0.2, abs=0.04) and r.tr21_dif_pv < 0.05
    assert annual_means(series[["A"]], power).shape == (28, 2)
