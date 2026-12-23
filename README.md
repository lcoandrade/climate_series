# climate-series

[![tests](https://github.com/lcoandrade/climate_series/actions/workflows/tests.yml/badge.svg)](https://github.com/lcoandrade/climate_series/actions/workflows/tests.yml)

Spectral, long-memory, chaos and trend analysis of daily climate series
from NASA POWER, for any variable and any location.

For each input file and each configured variable, the pipeline applies:

| Method | What it measures | Module |
|---|---|---|
| Fast Fourier transform (FFT) | Dominant periods of the series | `spectral.py` |
| Hurst R/S and DFA, without annual cycle and linear trend | Long-term memory (persistence) | `memory.py` |
| MSTL + linear regression | Trend over the whole record | `decomposition.py` |
| Generalized least squares with AR(1) and ARFIMA(1, d, 0) noise | Significance of the trend under short and long memory | `trends.py` |
| Maximal Lyapunov exponent (Rosenstein), optional | Sensitivity to initial conditions | `chaos.py` |

The code does not depend on the variable, the region or the country. All
of that is defined in a YAML configuration file and in the data folder.

This repository also holds the data and configuration of the article

> Oliveira de Andrade, L. C., Rodríguez-Espinosa, F., Tierra, A., Roldán-Segura, D.,
> & Sandoval-Zambrano, R. *Understanding air temperature changes in Ecuador in the
> context of climate change: A 40-year analysis*. Atmosphere (under review).

## Repository structure

```
.
├── config/
│   └── paper.yaml           # configuration of the article
├── data/
│   ├── raw/                 # NASA POWER daily point files (input of the pipeline)
│   ├── indices/             # ONI and PDO, from NOAA
│   ├── map/                 # country outlines used by the map
│   ├── stations.csv         # coordinates, grid cell and region of each file
│   └── README.md            # provenance and limitations of the data
├── src/climate_series/
│   ├── io.py                # reading of POWER files
│   ├── spectral.py          # FFT
│   ├── decomposition.py     # MSTL and trend regression
│   ├── memory.py            # Hurst R/S and DFA
│   ├── trends.py            # significance of the trends
│   ├── chaos.py             # Lyapunov exponent (disabled in the revised article)
│   ├── map.py               # map of the locations and grid cells
│   ├── plots.py             # figures
│   ├── pipeline.py          # processing of each file and variable
│   ├── stations.py          # table of input files
│   ├── config.py            # reading of the configuration
│   └── cli.py               # command line interface
├── scripts/
│   ├── article_figures.py   # summary figures of the article
│   ├── fft_red_noise.py     # test of the FFT peaks against red noise
│   ├── climate_indices.py   # lagged relation with ENSO (ONI) and the PDO
│   └── station_comparison/  # comparison with INAMHI, GHCN-M and NOAA stations
├── tests/
├── results/                 # outputs (generated, not versioned)
├── Makefile
├── pyproject.toml           # project metadata and dependencies
├── uv.lock                  # exact versions of every package
└── .python-version          # Python version used by uv
```

## Installation

The project uses [uv](https://docs.astral.sh/uv/), which installs the
Python version in `.python-version` and the exact package versions in
`uv.lock`.

```bash
git clone https://github.com/lcoandrade/climate_series.git
cd climate_series
make install          # uv sync
make test
```

## Reproducing the article

```bash
make run-test         # whole pipeline on 1984 only, about 1 minute (checks the installation)
make run              # all analyses
make map              # map of the cities and their grid cells
```

`run-test` writes to `results/test/`. Its numbers are not meaningful,
since one year is too short for the methods: periods that do not fit in
the shortened series are left out of MSTL,
with a warning, and the trend tests are skipped.

The configuration is that of the revised article. The version first
submitted, which reproduces its Tables 2, 3 and 4, is in the tag
`submitted-atmosphere` (`git checkout submitted-atmosphere`).

Results are written to `results/paper/T2M/`:

| File | Content |
|---|---|
| `report.csv` | One row per city: FFT periods, Hurst, DFA, trend and its significance |
| `summary.csv` | Maximum, minimum, mean and standard deviation over the distinct grid cells |
| `figures/<city>/<city>_mstl.pdf` | MSTL decomposition |
| `figures/<city>/<city>_regression.pdf` | Regression of the MSTL trend |
| `figures/<city>/<city>_hurst_rs.pdf`, `_hurst_dfa.pdf` | Exponent by subdivision level |
| `figures/<city>/<city>_fft.pdf` | Fourier spectrum |

The map is written to `results/paper/map.pdf`.

The largest FFT periods are not necessarily oscillations, since red noise also
has large magnitudes at long periods. They are tested against AR(1) and
ARFIMA(1, d, 0) noise, in a few seconds, by

```bash
uv run python scripts/fft_red_noise.py       # writes fft_*.csv to results/paper/article/
uv run python scripts/climate_indices.py     # writes indices_*.csv to the same folder
```

The second script correlates the monthly anomalies with the ONI and the PDO at
lags of 0 to 12 months, by cell and by region, and repeats the test of the FFT
peaks without the ONI signal. MERRA-2 is forced by observed sea surface
temperature, so part of the relation with ENSO is expected by construction,
especially in coastal and island cells.

Trend columns of `report.csv`, in °C per decade for temperature:

| Column | Content |
|---|---|
| `trend_decade`, `trend_sen` | Ordinary and Theil-Sen slopes of the annual means |
| `trend_short_*`, `trend_p_short`, `noise_ar1_phi` | Slope, 95% interval and p-value with AR(1) noise |
| `trend_long_*`, `trend_p_long`, `noise_phi`, `noise_d` | The same with ARFIMA(1, d, 0) noise |
| `trend_p_fgn`, `noise_fgn_h` | p-value and Hurst exponent with fractional Gaussian noise |
| `trend_begin` to `trend_r2` | Regression of the MSTL trend, descriptive only |

## Using other variables or another region

1. Download daily point files from the
   [POWER Data Access Viewer](https://power.larc.nasa.gov/data-access-viewer/)
   or the POWER API, in CSV format, one file per location. The file name
   (without `.csv`) is used as the station name.
2. Put them in a folder, for example `data/peru/`.
3. Copy `config/paper.yaml` to a new file and change `data_dir`,
   `output_dir`, `stations_table` and `variables`.
4. Run:

```bash
make variables CONFIG=config/peru.yaml   # lists the columns available in the files
make stations  CONFIG=config/peru.yaml   # writes the table of input files
make run       CONFIG=config/peru.yaml
```

Variables can also be chosen on the command line, without editing the
configuration:

```bash
uv run climate-series run --config config/paper.yaml --variables RH2M PRECTOTCORR
uv run climate-series run --config config/paper.yaml --stations quito cuenca
uv run climate-series run --config config/paper.yaml --start 1990-01-01 --end 2009-12-31 --output results/1990_2009
```

The period can also be set in the configuration (`period: start, end`).

Each variable gets its own folder under `output_dir`. In `stations.csv`,
columns added by hand (such as `region`) are kept when the table is
rebuilt.

## Running time

All analyses take about one minute per file and variable on a laptop. The Lyapunov exponent is much slower, because Rosenstein's
algorithm compares every pair of points of the series. `report.csv` is
saved after each file, so an interrupted run keeps the files already done.

## Reproducibility notes

- **Input files.** The header length of POWER files is detected, since it
  changes with the number of parameters requested. The missing value code
  (-999) is converted to NaN and removed only from the analyzed variable.
- **Annual cycle and trend.** Hurst R/S and DFA are applied to the residuals
  of a joint fit of a linear trend and three annual harmonics
  (`remove_cycle_and_trend`). Steps in the series are not removed and can
  raise the exponents.
- **Significance of the trends.** The p-value of a regression on the MSTL
  trend is meaningless, since that trend is a smooth curve. The tests in
  `trends.py` use the monthly anomalies of complete years. On simulated
  series without trend, the ARFIMA test rejects 6 to 8% of the time at the
  5% level, so p-values close to 0.05 should be read with caution.
- **Fitting modes of nolds.** The submitted Table 2 is reproduced with
  `hurst_rs(fit="poly")` and `dfa(fit_exp="RANSAC")`. Recent nolds versions
  use RANSAC by default for both, which changes the R/S maxima, so both
  modes are set explicitly in the configuration.
- **Random seed.** RANSAC draws random samples. `random_seed` makes the DFA
  values reproducible.
- **Smallest DFA box.** The last subdivision level includes 2-day boxes,
  where DFA with an ordinary least-squares fit is biased (alpha around 2.2
  on white noise). RANSAC discards that point. If `dfa_fit_exp` is changed
  to `poly`, the last level should be ignored.
- **Lyapunov periods.** The five leading FFT periods and their mean are used
  as minimum temporal separation. The analysis is disabled in
  `config/paper.yaml` (`lyapunov: enabled`), because it is not part of the
  revised article.
- **Grid cells.** Each POWER file represents a grid cell, not a weather
  station. Locations in the same cell have identical series and are flagged
  in `stations.csv` (`shared_cell`). In the article data, Ambato and
  Riobamba share a cell and count once in `summary.csv`. See `data/README.md`.

## Citation

See `CITATION.cff`. Please also acknowledge NASA POWER as indicated in
`data/README.md`.

## License

Code under the MIT License. Data from NASA POWER, redistributed under
NASA's open data policy.
