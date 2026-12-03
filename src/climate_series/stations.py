"""Table describing the input files (one row per location)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .io import list_stations, load_station, read_metadata


def grid_cell(lat: float, lon: float, lat_step: float, lon_step: float) -> str:
    """Identifier of the source grid cell that contains the point."""
    return f"{round((lat + 90) / lat_step)}_{round((lon + 180) / lon_step)}"


def station_table(data_dir: str | Path, variables: list[str], lat_step: float,
                  lon_step: float, existing: str | Path | None = None) -> pd.DataFrame:
    """Coordinates, grid cell and mean of each variable for every file.

    Locations falling in the same grid cell are flagged in ``shared_cell``,
    because their series are identical. Columns added by hand to an existing
    table (for example a region) are kept.
    """
    rows = []
    for p in list_stations(data_dir):
        m = read_metadata(p)
        d = load_station(p)
        row = {"station": m.name, "latitude": m.latitude, "longitude": m.longitude,
               "grid_cell": grid_cell(m.latitude, m.longitude, lat_step, lon_step),
               "cell_elevation_m": round(m.cell_elevation_m) if m.cell_elevation_m is not None else None,
               "first_day": d.index.min().date(), "last_day": d.index.max().date(),
               "n_days": len(d)}
        for v in variables:
            row[f"mean_{v}"] = round(d[v].mean(), 2)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["shared_cell"] = table.duplicated("grid_cell", keep=False)

    if existing and Path(existing).exists():
        old = pd.read_csv(existing)
        manual = [c for c in old.columns if c == "station" or c not in table.columns]
        table = old[manual].merge(table, on="station", how="right")
    return table
