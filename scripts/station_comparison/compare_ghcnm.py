"""Trends of the GHCN-M stations in 1984-2023, and Puyo against POWER.

    uv run python scripts/station_comparison/compare_ghcnm.py data_dir

Reads ghcnm_ecuador.csv from ``data_dir`` and writes ghcnm_trends.csv, with
the stations that have at least 240 months of unadjusted data. The trend of
the homogenized data needs at least 200 months.
"""
import sys
from pathlib import Path

import pandas as pd
from common import fit, monthly_index

from climate_series.io import load_station

ROOT = Path(__file__).resolve().parents[2]
PUYO = "ECM00084179"


def station_series(data: pd.DataFrame, version: str, station: str) -> pd.Series:
    q = data[(data.version == version) & (data.id == station) & data.year.between(1984, 2023)]
    return pd.Series(q.t.to_numpy(), monthly_index(q.year, q.month))


def trends(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for station in sorted(data.id.unique()):
        raw, adjusted = (station_series(data, v, station) for v in ("qcu", "qcf"))
        if len(raw) < 240:
            continue
        row = {"id": station}
        for name, s, minimum in (("unadjusted", raw, 240), ("homogenized", adjusted, 200)):
            row[f"{name}_n"] = len(s)
            _, row[f"{name}_trend"], row[f"{name}_p"] = (
                fit(s, 1984, 2023) if len(s) >= minimum else (0, float("nan"), float("nan")))
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    ghcnm = pd.read_csv(folder / "ghcnm_ecuador.csv")
    table = trends(ghcnm)
    table.round(4).to_csv(folder / "ghcnm_trends.csv", index=False)
    print(table.round(3).to_string(index=False))
    power = load_station(ROOT / "data/raw/puyo.csv").T2M.loc[:"2023"].resample("MS").mean()
    for version in ("qcu", "qcf"):
        s = station_series(ghcnm, version, PUYO)
        p = power.reindex(s.index)
        print(f"Puyo {version}, trend and p-value:", *(
            f"{name} {fit(x, 1984, 2023)[1]:+.3f} ({fit(x, 1984, 2023)[2]:.3f})"
            for name, x in (("station", s), ("POWER", p), ("difference", s - p))))
