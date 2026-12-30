"""Paired comparison of the INAMHI yearbooks with the POWER cell of each station.

    uv run --group stations python scripts/station_comparison/compare_inamhi.py data_dir

Reads the yearbooks in data/raw/inamhi_yearbooks/ and writes to ``data_dir``
inamhi_vs_power.csv, with one row per station. For each
estimate, _e is the station, _p is POWER in the same months, _dif is station
minus POWER, and _pv is the p-value, not corrected for multiple testing:

  tr    trend in 1994-2013 (degC per decade)
  d02   change in January 2002, within 1996-2007 (degC)
  d08   change in January 2008, within 1998-2013 (degC)

Also writes inamhi_power_monthly.csv, with the monthly pairs of these stations,
used by enso_inamhi.py. The 2014 yearbook is not used, because it has integer values only.
"""
import sys
from pathlib import Path

import pandas as pd
from common import YEARBOOKS, fit, monthly_index, power_daily

from climate_series.stations import grid_cell

ROOT = Path(__file__).resolve().parents[2]
MIN_MONTHS = 150
ESTIMATES = {"tr": (1994, 2013, None), "d02": (1996, 2007, 2002), "d08": (1998, 2013, 2008)}


def compare(monthly: pd.DataFrame, coordinates: pd.DataFrame, power) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table of estimates and table of monthly pairs. ``power`` is a DataArray of monthly means with dimensions time, lat and lon."""
    xy, rows = coordinates.set_index("code"), []
    pairs = []
    for code, g in monthly[(monthly.year <= 2013) & monthly.tmean.notna()].groupby("code"):
        if len(g) < MIN_MONTHS:
            continue
        if code not in xy.index:
            print("no coordinates:", code, g.station.iloc[0])
            continue
        lat, lon = xy.loc[code, ["latitude", "longitude"]]
        station = pd.Series(g.tmean.to_numpy(), monthly_index(g.year, g.month))
        cell = power.sel(lat=lat, lon=lon, method="nearest").to_series().reindex(station.index)
        pairs.append(pd.DataFrame({"code": code, "month": station.index, "station": station.to_numpy(),
                                   "power": cell.to_numpy()}))
        row = {"code": code, "station": g.station.iloc[-1], "latitude": lat, "longitude": lon,
               "grid_cell": grid_cell(lat, lon, 0.5, 0.625), "n": len(station)}
        for name, (first, last, step) in ESTIMATES.items():
            for suffix, s in (("e", station), ("p", cell), ("dif", station - cell)):
                _, row[f"{name}_{suffix}"], row[f"{name}_{suffix}_pv"] = fit(s, first, last, step, 0.7, 36)
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(pairs)


def summary(table: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name in ESTIMATES:
        d = table.dropna(subset=[f"{name}_e"])
        rows[name] = {"stations": len(d), "median_station": d[f"{name}_e"].median(),
                      "median_power": d[f"{name}_p"].median(),
                      "station_below_power": (d[f"{name}_dif"] < 0).sum(),
                      "difference_p<0.05": (d[f"{name}_dif_pv"] < 0.05).sum()}
    return pd.DataFrame(rows).T.round(3)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    box = power_daily(slice(-5.5, 2), slice(-92, -74)).resample(time="MS").mean()
    result, pairs = compare(pd.read_csv(YEARBOOKS / "inamhi_monthly.csv"),
                            pd.read_csv(YEARBOOKS / "inamhi_coordinates.csv"), box)
    pairs.round(3).to_csv(folder / "inamhi_power_monthly.csv", index=False)
    result.round(4).to_csv(folder / "inamhi_vs_power.csv", index=False)
    print("All stations\n", summary(result).to_string())
    cells = pd.read_csv(ROOT / "data/stations.csv").grid_cell
    print("Stations in the cells of the article\n", summary(result[result.grid_cell.isin(cells)]).to_string())
