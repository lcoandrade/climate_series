# climate-series

[![tests](https://github.com/lcoandrade/climate_series/actions/workflows/tests.yml/badge.svg)](https://github.com/lcoandrade/climate_series/actions/workflows/tests.yml)

Spectral, long-memory, chaos and trend analysis of daily climate series
from NASA POWER, for any variable and any location.

For each input file and each configured variable, the pipeline applies:

| Method | What it measures | Module |
|---|---|---|
| Fast Fourier transform (FFT) | Dominant periods of the series | `spectral.py` |
| Hurst R/S and DFA | Long-term memory (persistence) | `memory.py` |
| Maximal Lyapunov exponent (Rosenstein) | Sensitivity to initial conditions | `chaos.py` |
| MSTL + linear regression | Trend over the whole record | `decomposition.py` |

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
│   ├── stations.csv         # coordinates, grid cell and region of each file
│   └── README.md            # provenance and limitations of the data
├── src/climate_series/
│   ├── io.py                # reading of POWER files
│   ├── spectral.py          # FFT
│   ├── decomposition.py     # MSTL and trend regression
│   ├── memory.py            # Hurst R/S and DFA
│   ├── chaos.py             # Lyapunov exponent
│   ├── plots.py             # figures
│   ├── pipeline.py          # processing of each file and variable
│   ├── stations.py          # table of input files
│   ├── config.py            # reading of the configuration
│   └── cli.py               # command line interface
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
make run              # all analyses, including the Lyapunov exponent
make run-fast         # without the Lyapunov exponent
```

`run-test` writes to `results/test/`. Its numbers are not meaningful,
since one year is too short for the methods: periods that do not fit in
the shortened series are left out of MSTL and of the Lyapunov exponent,
with a warning.

Results are written to `results/paper/T2M/`:

| File | Content | Article |
|---|---|---|
| `report.csv` | One row per city: FFT periods, Hurst, DFA, Lyapunov, trend | Tables 1 to 4 |
| `summary.csv` | Maximum, minimum, mean and standard deviation over the cities | Tables 2, 3 and 4 |
| `figures/<city>/<city>_mstl.pdf` | MSTL decomposition | Figure 8 (Ambato) |
| `figures/<city>/<city>_regression.pdf` | Regression of the trend | Figure 9 (Ambato) |
| `figures/<city>/<city>_hurst_rs.pdf`, `_hurst_dfa.pdf` | Exponent by subdivision level | Figures 4 and 5 |
| `figures/<city>/<city>_lyapunov.pdf` | Lyapunov exponent by period | Figures 6 and 7 |
| `figures/<city>/<city>_fft.pdf` | Fourier spectrum | |

With `config/paper.yaml`, the summary statistics of Hurst R/S, DFA,
Lyapunov and trend variation match Tables 2, 3 and 4 of the article to the
third decimal place.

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
uv run climate-series run --config config/paper.yaml --stations quito cuenca --skip-lyapunov
uv run climate-series run --config config/paper.yaml --start 1990-01-01 --end 2009-12-31 --output results/1990_2009
```

The period can also be set in the configuration (`period: start, end`).

Each variable gets its own folder under `output_dir`. In `stations.csv`,
columns added by hand (such as `region`) are kept when the table is
rebuilt.

## Running time

FFT, MSTL, Hurst and DFA take about 45 s per file and variable on a
laptop. The Lyapunov exponent is much slower, because Rosenstein's
algorithm compares every pair of points of the series. `report.csv` is
saved after each file, so an interrupted run keeps the files already done.

## Reproducibility notes

- **Input files.** The header length of POWER files is detected, since it
  changes with the number of parameters requested. The missing value code
  (-999) is converted to NaN and removed only from the analyzed variable.
- **Fitting modes of nolds.** Table 2 is reproduced with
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
  as minimum temporal separation, as described in the article. Table 3 is
  reproduced only with the five periods: with three, the column of maxima
  differs. Adding the mean period does not change the statistics.
- **Grid cells.** Each POWER file represents a grid cell, not a weather
  station. Locations in the same cell have identical series and are flagged
  in `stations.csv` (`shared_cell`). In the article data, Ambato and
  Riobamba share a cell. See `data/README.md`.

## Citation

See `CITATION.cff`. Please also acknowledge NASA POWER as indicated in
`data/README.md`.

## License

Code under the MIT License. Data from NASA POWER, redistributed under
NASA's open data policy.
