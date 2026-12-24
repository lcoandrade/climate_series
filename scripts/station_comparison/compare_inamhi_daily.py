"""Extension of the INAMHI comparison to 2021 with the daily means of the conventional stations.

    uv run --group stations python scripts/station_comparison/compare_inamhi_daily.py daily_file data_dir

``daily_file`` is the text file of daily series of the conventional stations
that INAMHI provides on request (2000 to 2022). It is not in this repository
and must be requested from INAMHI. Its mean temperature is the mean of three
observations. Reads also inamhi_monthly.csv from ``data_dir``, written by
extract_inamhi_yearbooks.py.

Values more than 7 degC away from the median of the calendar month at the
station are discarded, and months need at least 20 daily values. The series of
each station joins the yearbooks, for 1994-1999, to the daily data, from 2000
onwards. The program prints how well both sources agree in 2000-2013.

Outputs, in ``data_dir``:

  inamhi_extended.csv         one row per station of mainland Ecuador with at
                              least 70% of the months of 1994-2021
  inamhi_extended_annual.csv  mean annual anomalies of these stations and of POWER

In the first file, _e is the station, _p is POWER in the same months, _dif is
station minus POWER, and _pv is the p-value, not corrected for multiple testing:

  tr13, tr21    trend in 1994-2013 and in 1994-2021 (degC per decade)
  enso13, enso21  the same trends with the ONI as an additional predictor
  d02           change in January 2002, within 1996-2007 (degC)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from common import fit, monthly_index, power_daily

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from climate_indices import read_oni  # noqa: E402
from enso_inamhi import REGION_LAG, region  # noqa: E402

TEMPERATURE = "Temperatura Media Diaria"
MAX_DEVIATION = 7      # degC
MIN_DAYS = 20
MONTHS = pd.date_range("1994-01-01", "2021-12-01", freq="MS")
ESTIMATES = {"tr13": (1994, 2013, None), "tr21": (1994, 2021, None), "d02": (1996, 2007, 2002)}
# Stations with another code in the yearbooks
YEARBOOK_CODES = {"MA2T": "M1094", "MA2U": "M1095", "MB93": "M1219", "MA54": "M1124", "MB91": "M1217",
                  "MB82": "M1208", "MB81": "M1207", "MA37": "M1107", "MA14": "M1040", "MA10": "M1036"}
LONGITUDES = {"M1124": -77.924}     # wrong in the file


def degrees(text: str) -> float:
    d, m, s = (float(x) for x in re.findall(r"[\d.]+", text))
    return (d + m / 60 + s / 3600) * (-1 if re.search("[SW]", text) else 1)


def read_daily(lines) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily mean temperature (code, date, value) and table of stations. The columns of the days come from the header."""
    code = title = ends = None
    values, sites = [], {}
    for line in lines:
        line = line.rstrip("\r\n")
        if re.search(r"\d\d/\d\d/\d{4}\s*$", line):
            title = line.strip()
        elif m := re.match(r"NOMBRE:\s+(.*?)\s+CODIGO:\s+(\S+)", line):
            name, code = m.groups()
        elif m := re.match(r"PERIODO: .*LATITUD: (.*?)\s+LONGITUD: (.*?)\s*ELEVACION:\s*([\d.]+)", line):
            sites[code] = (name, degrees(m[1]), LONGITUDES.get(code, degrees(m[2])), float(m[3]))
        elif line.startswith("ANIO DIA"):
            ends = [m.end() for m in re.finditer(r"\b\d+\b", line)][:31]
        elif title and title.startswith(TEMPERATURE) and (m := re.match(r"(\d{4})\s+(\d{1,2})\s", line)):
            for day, end in enumerate(ends, 1):
                if text := line[max(8, end - 8):end + 1].strip():
                    values.append((code, int(m[1]), int(m[2]), day, text))
    d = pd.DataFrame(values, columns=["code", "year", "month", "day", "value"])
    d["value"] = pd.to_numeric(d.value, errors="coerce")
    d["date"] = pd.to_datetime(d[["year", "month", "day"]], errors="coerce")
    d = d.dropna(subset=["date", "value"]).drop_duplicates(["code", "date"])
    stations = pd.DataFrame.from_dict(sites, orient="index", columns=["station", "latitude", "longitude", "elevation"])
    return d[["code", "date", "value"]], stations


def monthly_means(daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly means, one column per station, without the gross errors and the months with few days."""
    month = daily.date.dt.month
    deviation = (daily.value - daily.groupby(["code", month]).value.transform("median")).abs()
    print("daily values discarded:", (deviation > MAX_DEVIATION).sum())
    table = daily[deviation <= MAX_DEVIATION].pivot(index="date", columns="code", values="value").resample("MS")
    return table.mean().where(table.count() >= MIN_DAYS)


def yearbook_means(monthly: pd.DataFrame) -> pd.DataFrame:
    """Yearbooks of 1994-2013, one column per station, with the codes of the daily file."""
    y = monthly[(monthly.year <= 2013) & monthly.tmean.notna()].copy()
    y["code"] = [YEARBOOK_CODES.get(c, "M0" + c[1:] if len(c) == 4 else c) for c in y.code]
    y["date"] = monthly_index(y.year, y.month)
    return y.drop_duplicates(["code", "date"]).pivot(index="date", columns="code", values="tmean")


def join(daily: pd.DataFrame, yearbooks: pd.DataFrame) -> pd.DataFrame:
    """Yearbooks up to 1999 and daily data from 2000 onwards."""
    both = [c for c in daily if c in yearbooks]
    difference = (daily[both] - yearbooks[both]).stack().dropna().abs()
    print(f"months in both sources: {len(difference)}, within 0.1 degC: {(difference < 0.101).mean():.1%}")
    series = daily.reindex(MONTHS)
    for c in both:
        series[c] = series[c].combine_first(yearbooks[c][:"1999-12"])
    return series


def anomalies(series: pd.Series) -> pd.Series:
    s = series.dropna()
    return s - s.groupby(s.index.month).transform("mean")


def trend_with_index(series: pd.Series, index: pd.Series, first: int, last: int) -> tuple[float, float]:
    """Trend (per decade) of the monthly anomalies, with ``index`` as a second predictor and Newey-West errors."""
    y = anomalies(series[str(first):str(last)])
    decades = (y.index.year + (y.index.month - 0.5) / 12).to_numpy() / 10
    x = sm.add_constant(np.column_stack([decades - decades.mean(), index.reindex(y.index)]))
    r = sm.OLS(y.to_numpy(), x).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    return r.params[1], r.pvalues[1]


def compare(series: pd.DataFrame, power: pd.DataFrame, stations: pd.DataFrame, oni: pd.Series) -> pd.DataFrame:
    """Table of estimates. ``power`` has the monthly means of the cell of each station, in the same columns."""
    rows = []
    for code in series:
        site = stations.loc[code]
        place = region(site.longitude, site.elevation)
        station = series[code]
        cell = power[code].reindex(series.index).where(station.notna())
        if place == "Galapagos" or np.isnan(fit(station, 1994, 2021, min_coverage=0.7)[1]):
            continue
        row = {"code": code, **site, "region": place, "months": station.notna().sum()}
        index = oni.shift(REGION_LAG[place])
        for suffix, s in (("e", station), ("p", cell), ("dif", station - cell)):
            for name, (first, last, step) in ESTIMATES.items():
                _, row[f"{name}_{suffix}"], row[f"{name}_{suffix}_pv"] = fit(s, first, last, step, 0.7, 36)
            for name, last in (("enso13", 2013), ("enso21", 2021)):
                row[f"{name}_{suffix}"], row[f"{name}_{suffix}_pv"] = trend_with_index(s, index, 1994, last)
        rows.append(row)
    return pd.DataFrame(rows)


def annual_means(series: pd.DataFrame, power: pd.DataFrame) -> pd.DataFrame:
    """Annual means of the mean anomaly of the stations and of POWER in the same months."""
    cells = power[series.columns].reindex(series.index).where(series.notna())
    mean = pd.DataFrame({name: d.apply(anomalies).mean(axis=1) for name, d in (("station", series), ("power", cells))})
    return mean.groupby(mean.index.year).mean().rename_axis("year")


def ar1_trend(annual: pd.Series) -> tuple[float, float]:
    """Trend (per decade) of an annual series with AR(1) errors, and its p-value."""
    r = sm.GLSAR(annual.to_numpy(), sm.add_constant(annual.index.to_numpy() / 10), 1).iterative_fit(20)
    return r.params[1], r.pvalues[1]


def summary(table: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name in ("tr13", "tr21", "enso13", "enso21", "d02"):
        e, p, d = (table[f"{name}_{s}"] for s in ("e", "p", "dif"))
        rows[name] = {"stations": e.notna().sum(), "median_station": e.median(), "median_power": p.median(),
                      "station_positive": (e > 0).sum(),
                      "station_positive_p<0.05": ((e > 0) & (table[f"{name}_e_pv"] < 0.05)).sum(),
                      "station_below_power": (d < 0).sum(),
                      "difference_p<0.05": (table[f"{name}_dif_pv"] < 0.05).sum()}
    return pd.DataFrame(rows).T.round(3)


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    with open(sys.argv[1], encoding="latin-1") as file:
        daily, stations = read_daily(file)
    series = join(monthly_means(daily), yearbook_means(pd.read_csv(folder / "inamhi_monthly.csv")))
    box = power_daily(slice(-5.5, 2), slice(-92, -74)).resample(time="MS").mean()
    power = pd.DataFrame({c: box.sel(lat=stations.latitude[c], lon=stations.longitude[c], method="nearest").to_series()
                          for c in series})
    oni = read_oni(ROOT / "data/indices/oni.ascii.txt")
    oni.index = oni.index.to_timestamp()
    table = compare(series, power, stations, oni)
    table.round(4).to_csv(folder / "inamhi_extended.csv", index=False)
    print(summary(table).to_string())
    annual = annual_means(series[table.code], power)
    annual.round(4).to_csv(folder / "inamhi_extended_annual.csv")
    for name, s in (("stations", annual.station), ("POWER", annual.power), ("difference", annual.station - annual.power)):
        print("mean series, {}: {:+.2f} degC per decade (p = {:.3f})".format(name, *ar1_trend(s)))
