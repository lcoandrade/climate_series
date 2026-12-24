# Comparison of NASA POWER with station records

Scripts of the comparison with station records described in the revised article.
The station data are not in this repository: they must be obtained from the
sources below. Every script takes its folders as arguments; the commands
here use `data/station_comparison/`, which git ignores.

| Script | Input | Output |
|---|---|---|
| `extract_inamhi_yearbooks.py` | Yearbook PDFs, named `YYYY.pdf`, from [INAMHI](https://servicios.inamhi.gob.ec/anuarios-metereologicos/) | `inamhi_monthly.csv`, `inamhi_coordinates.csv` |
| `compare_inamhi.py` | The two files above; POWER is read from the public NASA bucket | `inamhi_vs_power.csv` (paired comparison of trends and of the change in 2002), `inamhi_power_monthly.csv` |
| `compare_inamhi_daily.py` | Text file of daily mean temperatures of the conventional stations, 2000 to 2022, provided by INAMHI on request, and `inamhi_monthly.csv` | `inamhi_extended.csv` (trends of 1994–2021), `inamhi_extended_annual.csv` |
| `enso_inamhi.py` | The files above, `data/indices/oni.ascii.txt` and the elevation of the cells, from the POWER API | `enso_stations.csv`, `enso_regions.csv`, `enso_lags.csv` |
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
uv run python scripts/station_comparison/extract_inamhi_yearbooks.py path/to/pdfs $D
uv run --group stations python scripts/station_comparison/compare_inamhi.py $D
uv run --group stations python scripts/station_comparison/compare_inamhi_daily.py path/to/daily.txt $D
uv run python scripts/station_comparison/enso_inamhi.py $D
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

## Extension to 2021

`compare_inamhi_daily.py` joins the yearbooks, for 1994–1999, to the monthly
means of the daily data, from 2000 onwards. The daily data were provided by
INAMHI for this research. They are not redistributed here, nor is any series
derived from them, and must be requested from INAMHI.

## Limitations

- The INAMHI series are not homogenized. The extraction from the PDFs was
  checked against the original pages by sampling and, for 2000–2013, against
  the daily data.
- INAMHI warns that the daily data may still contain errors. Fewer stations
  have data at the end of the period.
- Newey-West errors are too small in short autocorrelated series, and the
  p-values are not corrected for multiple testing. Counts of significant
  differences are indicative.
- The change in January 2002 was found in the data, so its test is exploratory.
