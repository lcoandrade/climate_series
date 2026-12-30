# Comparison of NASA POWER with station records

Scripts of the comparison with station records described in the revised article.

| Data | Where | In the repository |
|---|---|---|
| Monthly means of the INAMHI yearbooks, 1994–2014 | `data/raw/inamhi_yearbooks/` | Yes, extracted from the public PDFs |
| Daily means of the INAMHI conventional stations, 2000–2022 | `data/raw/inamhi_daily/` | **No**, ignored by git. Must be requested from INAMHI and prepared (see below) |
| GHCN-M and NOAA records | `data/station_comparison/` | No, downloaded from NOAA |

The outputs go to the folder given as argument. The commands here use
`data/station_comparison/`, which git ignores.

## Daily data of INAMHI

The daily means were provided by INAMHI on request and **are not distributed
with this repository**. To repeat the analyses that need them:

1. Request from INAMHI (<https://www.inamhi.gob.ec>) the daily mean temperature
   of the conventional stations. The file is a text report with one block per
   station, variable and year; extract it if it comes in a `.rar` archive.
2. Prepare it:

   ```bash
   uv run python scripts/station_comparison/prepare_inamhi_daily.py path/to/raw_file
   ```

   This writes `daily_mean.csv` (code, date, tmean) and `stations.csv` to
   `data/raw/inamhi_daily/`. Who already has these two files only needs to
   copy the folder `inamhi_daily` into `data/raw/`.

`compare_inamhi_daily.py`, `station_methods.py`, `station_figures.py` and
`station_checks.py` need this folder. The other
scripts do not.

## Scripts

| Script | Input | Output |
|---|---|---|
| `extract_inamhi_yearbooks.py` | Yearbook PDFs, named `YYYY.pdf`, from [INAMHI](https://servicios.inamhi.gob.ec/anuarios-metereologicos/) | `inamhi_monthly.csv`, `inamhi_coordinates.csv`, already in `data/raw/inamhi_yearbooks/` |
| `prepare_inamhi_daily.py` | Text file of daily data provided by INAMHI on request | `daily_mean.csv`, `stations.csv`, in `data/raw/inamhi_daily/` |
| `compare_inamhi.py` | Yearbooks; POWER is read from the public NASA bucket | `inamhi_vs_power.csv` (paired comparison of trends and of the change in 2002), `inamhi_power_monthly.csv` |
| `compare_inamhi_daily.py` | Prepared daily data and yearbooks | `inamhi_extended.csv` (trends of 1994–2021), `inamhi_extended_annual.csv` |
| `station_methods.py` | Prepared daily data, yearbooks and `data/indices/oni.ascii.txt` | `methods_spectrum.csv`, `methods_trend.csv`, `methods_enso.csv`, `methods_memory.csv`, `methods_mstl.csv` (methods of the article on the long series) |
| `station_figures.py` | Prepared daily data and the outputs of `compare_inamhi.py`, `compare_inamhi_daily.py` and `station_methods.py` | Figures of the article with the station data: map, availability, annual cycle, memory and MSTL trend components |
| `station_checks.py` | Prepared daily data and yearbooks | Prints the false positives of the trend tests in series with the gaps of a station |
| `enso_inamhi.py` | Outputs of `compare_inamhi.py`, `data/indices/oni.ascii.txt` and the elevation of the cells, from the POWER API | `enso_stations.csv`, `enso_regions.csv`, `enso_lags.csv` |
| `convert_ghcnm.py` | Extracted `qcu` and `qcf` archives of [GHCN-M v4](https://www.ncei.noaa.gov/pub/data/ghcn/v4/) | `ghcnm_ecuador.csv` |
| `compare_ghcnm.py` | The file above and `data/raw/puyo.csv` | `ghcnm_trends.csv` (trends of the long records) and the Puyo comparison |
| `download_noaa_hourly.py` | Downloads NOAA Global Hourly itself | `noaa_temperature.csv.gz`, `noaa_stations.csv`, `noaa_coverage.csv` |
| `compare_noaa.py` | The files above; POWER from the public NASA bucket | `noaa_vs_power_<airport>.csv` |

`common.py` holds the regression: monthly anomalies, least squares and
Newey-West errors with 12 lags. The extraction needs `pdftotext`, from
poppler (`brew install poppler` or `apt install poppler-utils`).

```bash
D=data/station_comparison
uv sync --group stations
uv run python scripts/station_comparison/extract_inamhi_yearbooks.py path/to/pdfs   # optional, the result is in data/raw
uv run python scripts/station_comparison/prepare_inamhi_daily.py path/to/raw_file   # needs the file of INAMHI
uv run --group stations python scripts/station_comparison/compare_inamhi.py $D
uv run --group stations python scripts/station_comparison/compare_inamhi_daily.py $D
uv run --group stations python scripts/station_comparison/station_methods.py $D   # about 10 minutes on 4 cores
uv run python scripts/station_comparison/enso_inamhi.py $D
uv run --group stations python scripts/station_comparison/station_figures.py $D
uv run --group stations python scripts/station_comparison/station_checks.py
uv run python scripts/station_comparison/convert_ghcnm.py path/to/ghcnm $D
uv run python scripts/station_comparison/compare_ghcnm.py $D
uv run python scripts/station_comparison/download_noaa_hourly.py $D
uv run --group stations python scripts/station_comparison/compare_noaa.py $D
uv run python scripts/article_figures.py      # figures, after "make run"
```

## Regions of the stations

`enso_inamhi.py` groups the stations by the elevation in the yearbooks (Sierra
above 1200 m) and, below that, by the side of the Andes. It repeats the
regional results with limits of 1000 and 1500 m, without the stations between
1000 and 2000 m, and without those more than 1000 m above or below the mean
elevation of their cell.

## Methods of the article on the station series

`station_methods.py` applies the FFT, Hurst R/S, DFA, MSTL and the trend tests to
the nine stations of the article's cells that have at least 70% of the months of
1994–2021 (seven cells). POWER is analyzed with the same gaps. The spectral and
memory tests simulate noise with the gaps of each station, and the trend tests use
the exact likelihood of the observed months, without interpolation. MSTL does not
accept gaps, so they are filled before it. Records of 22 to 28 years cannot
resolve decadal variability.

## Extension to 2021

`compare_inamhi_daily.py` joins the yearbooks, for 1994–1999, to the monthly
means of the daily data, from 2000 onwards. The daily data were provided by
INAMHI for this research. They are not redistributed here, nor is any series
derived from them, and must be requested from INAMHI.

## Limitations

- The yearbooks of 2005 and before give wrong longitudes for Inguincho and El
  Labrado, which put them in the neighboring cell. The coordinates come first
  from the yearbook of 2011.
- The INAMHI series are not homogenized. The extraction from the PDFs was
  checked against the original pages by sampling and, for 2000–2013, against
  the daily data.
- INAMHI warns that the daily data may still contain errors. Fewer stations
  have data at the end of the period.
- Newey-West errors are too small in short autocorrelated series, and the
  p-values are not corrected for multiple testing. Counts of significant
  differences are indicative.
- The change in January 2002 was found in the data, so its test is exploratory.
