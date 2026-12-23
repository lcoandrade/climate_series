"""Sensitivity checks of the revised article, over the distinct grid cells.

    uv run python scripts/sensitivity_checks.py [--config FILE] [--output DIR]

- MSTL: change over the record with the three leading FFT periods, and with
  the annual and semiannual periods only.
- FFT: leading periods of the daily series as in the article, without the
  linear trend, and without the trend and with a Hann window.
- Trend tests: Ljung-Box test (12 lags) and lag-1 autocorrelation of the
  innovations left by the AR(1) and ARFIMA(1, d, 0) noise models. The degrees
  of freedom are 12 minus the number of fitted noise parameters.
- Amazonian cells: humidity, precipitation and diurnal temperature range of
  the same POWER files before and after 2008. The year was chosen after
  inspecting the temperature of Nueva Loja, and all the variables come from
  the same reanalysis.

Outputs: sensitivity_mstl_fft_residuals.csv, amazon_moisture.csv and mstl.png
(decomposition of the cell of Ambato and Riobamba).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular, toeplitz
from scipy.signal import detrend
from statsmodels.stats.diagnostic import acorr_ljungbox

from climate_series.config import load_config
from climate_series.decomposition import decompose
from climate_series.io import load_station, load_variable
from climate_series.spectral import dominant_periods
from climate_series.trends import ar1_trend, arfima_acf, arfima_trend, complete_years

ROOT = Path(__file__).resolve().parents[1]
MOISTURE = ["T2M", "RH2M", "PRECTOTCORR", "DTR"]


def monthly_anomalies(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Monthly anomalies of the complete years and their time in decades, as in the trend tests."""
    s = complete_years(series)
    monthly = s.groupby([s.index.year, s.index.month]).mean()
    year, month = (monthly.index.get_level_values(i).to_numpy() for i in (0, 1))
    return (monthly - monthly.groupby(month).transform("mean")).to_numpy(), (year + (month - 0.5) / 12) / 10


def innovations(y: np.ndarray, decades: np.ndarray, fit: dict) -> np.ndarray:
    """Residuals of a fitted trend, whitened with the fitted noise model."""
    phi, d = (*fit["params"], 0.0)[:2]
    residuals = y - fit["slope"] * (decades - decades.mean())
    chol = cholesky(toeplitz(arfima_acf(len(y), phi, d)), lower=True)
    return solve_triangular(chol, residuals - residuals.mean(), lower=True)


def check_cell(path: Path) -> dict:
    series = load_variable(path, "T2M").T2M
    x = series.to_numpy(float)
    straight = detrend(x)
    periods = dominant_periods(x)
    row = {"station": path.stem,
           "periods": " ".join(map(str, periods)),
           "periods_detrended": " ".join(map(str, dominant_periods(straight))),
           "periods_detrended_hann": " ".join(map(str, dominant_periods(straight * np.hanning(len(x))))),
           "change_fft_periods": decompose(series, periods[:3]).variation,
           "change_annual_semiannual": decompose(series, [182, 365]).variation}
    y, decades = monthly_anomalies(series)
    for name, fit in (("ar1", ar1_trend(y, decades)), ("arfima", arfima_trend(y, decades))):
        e = innovations(y, decades, fit)
        row[f"ljung_box_p_{name}"] = acorr_ljungbox(e, lags=[12], model_df=len(fit["params"])).lb_pvalue.iloc[0]
        row[f"residual_r1_{name}"] = np.corrcoef(e[1:], e[:-1])[0, 1]
    return row


def moisture(path: Path) -> list[dict]:
    """Means of 2003-2007 and 2009-2013, and correlation with T2M (annual, detrended)."""
    d = load_station(path).loc["1984":"2023"]
    d["DTR"] = d.T2M_MAX - d.T2M_MIN
    annual = d.groupby(d.index.year)[MOISTURE].mean()
    annual["PRECTOTCORR"] *= 365.25
    return [{"station": path.stem, "variable": v, "mean_2003_2007": annual[v].loc[2003:2007].mean(),
             "mean_2009_2013": annual[v].loc[2009:2013].mean(),
             "correlation_with_t2m": np.corrcoef(detrend(annual[v]), detrend(annual.T2M))[0, 1]}
            for v in MOISTURE]


def mstl_figure(path: Path, output: Path) -> None:
    series = load_variable(path, "T2M").T2M
    periods = sorted(dominant_periods(series.to_numpy(float))[:3])
    res = decompose(series, periods).decomposition
    parts = [("Observed", series), ("Trend", res.trend)]
    parts += [(f"Seasonal component, {p} days", res.seasonal[f"seasonal_{p}"]) for p in periods]
    parts += [("Remainder", res.resid)]
    fig, axs = plt.subplots(len(parts), 1, figsize=(6.3, 7.2), sharex=True)
    for ax, (title, y) in zip(axs, parts):
        ax.plot(series.index, y, color="#0072B2", lw=1.4 if title == "Trend" else 0.35)
        ax.set_title(f"({'abcdefgh'[list(axs).index(ax)]}) {title}", loc="left", fontsize=9, pad=3)
        ax.set_ylabel("°C")
    axs[-1].set_xlabel("Year")
    axs[-1].set_xlim(series.index[0], series.index[-1])
    fig.align_ylabels(axs)
    fig.tight_layout(h_pad=0.5)
    fig.savefig(output, dpi=300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=ROOT / "config/paper.yaml")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    cfg = load_config(args.config, root=ROOT)
    out = args.output or cfg.output_dir / "article"
    out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(cfg.resolve(cfg["stations_table"])).drop_duplicates("grid_cell")
    paths = [cfg.data_dir / f"{s}.csv" for s in cells.station]
    with ProcessPoolExecutor() as pool:
        table = pd.DataFrame(pool.map(check_cell, paths))
    table.round(4).to_csv(out / "sensitivity_mstl_fft_residuals.csv", index=False)
    amazon = [cfg.data_dir / f"{s}.csv" for s in cells.station[cells.region == "Amazon"]]
    wet = pd.DataFrame([r for p in amazon for r in moisture(p)])
    wet.round(3).to_csv(out / "amazon_moisture.csv", index=False)
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.7})
    mstl_figure(cfg.data_dir / "ambato.csv", out / "mstl.png")
    print(table.drop(columns=["periods", "periods_detrended", "periods_detrended_hann"]).round(3).to_string(index=False))
    print(wet.round(2).to_string(index=False))
