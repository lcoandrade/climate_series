"""Prepares the daily mean temperatures of INAMHI for the scripts of this folder.

    uv run python scripts/station_comparison/prepare_inamhi_daily.py raw_file [output_dir]

``raw_file`` is the text file of daily series of the conventional stations
that INAMHI provides on request, 2000 to 2022 (if it comes in a .rar archive,
extract it first). It has several variables; only the daily mean temperature,
which is the mean of three observations, is used.

Dates that do not exist, repeated days and values more than 7 degC away from
the median of the calendar month at the station are discarded. Nothing is
filled. The longitude of one station, wrong in the file, is corrected.

Outputs, in data/raw/inamhi_daily/ by default, which git ignores:

  daily_mean.csv   code, date, tmean (degC)
  stations.csv     code, station, latitude, longitude, elevation (m), first_day, last_day, n_days

The data are not redistributed with this repository. Do not commit them.
"""
import re
import sys
from pathlib import Path

import pandas as pd
from common import DAILY

TEMPERATURE = "Temperatura Media Diaria"
MAX_DEVIATION = 7      # degC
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


def without_gross_errors(daily: pd.DataFrame) -> pd.DataFrame:
    """Without the values too far from the median of the calendar month at the station."""
    median = daily.groupby(["code", daily.date.dt.month]).value.transform("median")
    return daily[(daily.value - median).abs() <= MAX_DEVIATION]


def prepare(lines) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tables daily_mean and stations."""
    raw, stations = read_daily(lines)
    daily = without_gross_errors(raw).rename(columns={"value": "tmean"}).sort_values(["code", "date"])
    print(f"{len(daily)} daily values of {daily.code.nunique()} stations, {len(raw) - len(daily)} discarded as gross errors")
    days = daily.groupby("code").date.agg(first_day="min", last_day="max", n_days="size")
    stations = stations.join(days, how="inner").rename_axis("code").sort_index().reset_index()
    return daily, stations.round({"latitude": 4, "longitude": 4})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else DAILY
    with open(sys.argv[1], encoding="latin-1") as file:
        daily_mean, station_list = prepare(file)
    if daily_mean.empty:
        sys.exit("No daily mean temperature found in the file")
    out.mkdir(parents=True, exist_ok=True)
    daily_mean.to_csv(out / "daily_mean.csv", index=False)
    station_list.to_csv(out / "stations.csv", index=False)
    print("written to", out)
