"""Monthly means of the stations in Ecuador from GHCN-M version 4.

    uv run python scripts/station_comparison/convert_ghcnm.py ghcnm_dir output_dir

``ghcnm_dir`` is the folder with the extracted archives of the unadjusted (qcu)
and homogenized (qcf) data, from https://www.ncei.noaa.gov/pub/data/ghcn/v4/
Output: ghcnm_ecuador.csv (version, id, year, month, t, flags).
"""
import sys
from pathlib import Path

import pandas as pd


def read_dat(path: Path, version: str, country: str = "EC") -> list[tuple]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith(country):
                for m in range(12):
                    value = int(line[19 + 8 * m:24 + 8 * m])
                    if value != -9999:
                        rows.append((version, line[:11], int(line[11:15]), m + 1, value / 100,
                                     line[24 + 8 * m:27 + 8 * m]))
    return rows


if __name__ == "__main__":
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [r for v in ("qcu", "qcf") for r in read_dat(next(source.rglob(f"*{v}.dat")), v)]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["version", "id", "year", "month", "t", "flags"]).to_csv(
        out / "ghcnm_ecuador.csv", index=False)
