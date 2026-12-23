"""Paired comparison of four airport records from NOAA with POWER.

    uv run --group stations python scripts/station_comparison/compare_noaa.py data_dir

Reads noaa_temperature.csv.gz from ``data_dir``. The daily value is the mean
of the readings at 07, 13 and 19 h, and months need 15 common days. Writes
noaa_vs_power_<airport>.csv (monthly means) and prints the estimates.
"""
import sys
from pathlib import Path

import pandas as pd
from common import fit, power_daily

# NOAA identifier and last month used. The Quito airport moved in 2013.
AIRPORTS = {
    "guayaquil": ("84203099999", "2023-12"),
    "quito": ("84071099999", "2013-01"),
    "manta": ("84117099999", "2023-12"),
    "latacunga": ("84123099999", "2023-12"),
}


def monthly_pairs(readings: pd.DataFrame, power: pd.Series, min_days: int = 15) -> pd.DataFrame:
    """Monthly means over the days present in both records."""
    daily = pd.DataFrame({"station": readings.dropna().mean(axis=1)})
    daily["power"] = power.reindex(daily.index)
    groups = daily.dropna().groupby(pd.Grouper(freq="MS"))
    return groups.mean()[groups.size() >= min_days]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    obs = pd.read_csv(folder / "noaa_temperature.csv.gz", dtype={"id": str}, parse_dates=["date"])
    sites = pd.read_csv(folder / "noaa_stations.csv", dtype={"id": str}).set_index("id")
    for name, (station, last) in AIRPORTS.items():
        cell = power_daily(float(sites.LAT[station]), float(sites.LON[station])).to_series()
        readings = obs[obs.id == station].set_index("date")[["t07", "t13", "t19"]]
        m = monthly_pairs(readings, cell).loc[:last]
        m.round(3).to_csv(folder / f"noaa_vs_power_{name}.csv", index_label="month")
        for label, args in (("trend", (1984, 2023)), ("change in 2002", (1996, 2007, 2002))):
            print(name, len(m), label, *(f"{k} {fit(x, *args)[1]:+.2f} (p={fit(x, *args)[2]:.3f})" for k, x in
                  (("station", m.station), ("POWER", m.power), ("difference", m.station - m.power))))
