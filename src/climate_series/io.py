"""Reading of NASA POWER daily point files (CSV)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

END_OF_HEADER = "-END HEADER-"
MISSING_VALUE = -999


@dataclass
class StationMetadata:
    name: str
    latitude: float
    longitude: float
    cell_elevation_m: float | None          # mean elevation of the source grid cell
    variables: dict[str, str] = field(default_factory=dict)   # name -> description


def _header(path: Path) -> list[str]:
    """Lines of the POWER header, up to and including ``-END HEADER-``."""
    lines = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            lines.append(line.rstrip("\n"))
            if line.strip() == END_OF_HEADER:
                return lines
    raise ValueError(f"{path}: '{END_OF_HEADER}' not found, not a POWER CSV file")


def read_metadata(path: str | Path) -> StationMetadata:
    """Coordinates, grid-cell elevation and variable list from the header.

    The number of header lines depends on how many parameters were
    requested, so the header is read until its end marker. Field names are
    matched without regard to case, since POWER changed their
    capitalization between versions.
    """
    path = Path(path)
    header = _header(path)
    text = " ".join(header)
    loc = re.search(r"Latitude\s+(-?[\d.]+)\s+Longitude\s+(-?[\d.]+)", text, re.IGNORECASE)
    if not loc:
        raise ValueError(f"{path}: coordinates not found in the header")
    elev = re.search(r"region = (-?[\d.]+)\s*meters", text, re.IGNORECASE)

    variables, in_params = {}, False
    for line in header:
        if line.lower().startswith("parameter(s):"):
            in_params = True
            continue
        if in_params and line.strip() and line.strip() != END_OF_HEADER:
            name, _, desc = line.strip().partition(" ")
            variables[name] = desc.strip()
    return StationMetadata(path.stem, float(loc.group(1)), float(loc.group(2)),
                           float(elev.group(1)) if elev else None, variables)


def load_station(path: str | Path) -> pd.DataFrame:
    """All columns of one POWER file, indexed by date.

    The POWER missing value code (-999) is replaced by NaN. Missing values
    are not dropped here, because they may affect only some variables.
    """
    path = Path(path)
    data = pd.read_csv(path, skiprows=len(_header(path)))
    data["DATE"] = pd.to_datetime(data["YEAR"] * 1000 + data["DOY"], format="%Y%j")
    data = data.set_index("DATE")
    data = data.mask(data == MISSING_VALUE)
    data["DAY"] = data.index.day
    data["MONTH"] = data.index.month
    return data


def load_variable(path: str | Path, variable: str, start: str | None = None,
                  end: str | None = None) -> pd.DataFrame:
    """Calendar columns plus one variable, without the days where it is missing.

    ``start`` and ``end`` (YYYY-MM-DD, inclusive) restrict the period.
    """
    data = load_station(path).loc[start:end]
    if data.empty:
        raise ValueError(f"{Path(path).name}: no data between {start} and {end}")
    if variable not in data.columns:
        raise KeyError(f"{Path(path).name} has no column '{variable}'. "
                       f"Available: {', '.join(read_metadata(path).variables)}")
    return data[["YEAR", "DOY", "MONTH", "DAY", variable]].dropna(subset=[variable])


def list_stations(data_dir: str | Path) -> list[Path]:
    """All CSV files of a directory, in alphabetical order."""
    files = sorted(Path(data_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {data_dir}")
    return files
