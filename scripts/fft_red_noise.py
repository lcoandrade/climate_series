"""Test of the FFT peaks against red noise, over the distinct grid cells.

    uv run python scripts/fft_red_noise.py [--config FILE] [--output DIR] [--simulations N]

Any red-noise series has large magnitudes at long periods, so the largest FFT
peaks are not necessarily oscillations. The periodogram of the monthly
anomalies of 1984-2023 (no annual cycle, no linear trend) is divided by a
noise spectrum fitted to the same series, and the ratio is compared with that
of simulated noise submitted to the same steps, including the fit. Two noise
models are used: AR(1) and ARFIMA(1, d, 0), which allows long memory.

The Fourier periods of 40 years of months, 14610/k days, are those of the
daily FFT. The annual and semiannual peaks are tested in the monthly means,
against the noise fitted to the anomalies.

The noise is simulated with the correlation observed between cells, so that
the number of cells with a significant peak can also be tested.

Outputs: fft_peaks.csv (cell by period), fft_periods.csv (all the cells by
period), fft_band.csv (variance between 2 and 7 years, and the seasonal cycles)
and fft_band_joint.csv (number of cells with excess variance in that band).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular, toeplitz

from climate_series.config import load_config
from climate_series.io import load_station, read_metadata
from climate_series.stations import grid_cell
from climate_series.trends import D_MAX, arfima_acf, complete_years

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"AR(1)": [0.0], "ARFIMA(1,d,0)": np.append(np.arange(0, 0.49, 0.03), D_MAX)}
PHI = np.arange(-0.3, 0.97, 0.02)


def anomalies(means: np.ndarray) -> np.ndarray:
    """Monthly means (time, series) without monthly climatology and linear trend."""
    x = means - np.tile(means.reshape(-1, 12, means.shape[1]).mean(axis=0), (len(means) // 12, 1))
    t = np.arange(len(x)) - (len(x) - 1) / 2
    return x - np.outer(t, t @ x / (t @ t))


def periodogram(x: np.ndarray) -> np.ndarray:
    """Harmonics 1 to n/2-1 along the first axis."""
    return np.abs(np.fft.rfft(x, axis=0)[1:len(x) // 2]) ** 2 / len(x)


class Noise:
    """Noise spectra on a grid of parameters, fitted by the Whittle likelihood."""

    def __init__(self, n: int, d_values):
        w = 2 * np.pi * np.arange(1, n // 2) / n
        self.parameters = [(phi, d) for d in d_values for phi in PHI]
        # the expected periodogram of n values, which includes the leakage of long memory
        lags = np.arange(n)
        weights = (1 - lags / n) * np.where(lags == 0, 1, 2)
        cosines = np.cos(np.outer(w, lags)) * weights
        self.spectra = np.array([cosines @ arfima_acf(n, phi, d) for phi, d in self.parameters])
        k = np.arange(1, n // 2)
        self.used = k % (n // 12) != 0                  # harmonics of the year were removed

    def fit(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ratio of the periodogram to the best noise spectrum, and index of that spectrum."""
        s = self.spectra[:, self.used]
        scale = (1 / s) @ p[self.used] / s.shape[1]
        cost = np.log(scale) + np.log(s).mean(axis=1)[:, None]
        best = cost.argmin(axis=0)
        level = scale[best, np.arange(p.shape[1])]
        return p / (self.spectra[best].T * level), best


def monthly_means(cfg) -> tuple[list[str], np.ndarray]:
    names, columns, cells = [], [], set()
    g = cfg["grid"]
    for path in sorted(cfg.data_dir.glob("*.csv")):
        m = read_metadata(path)
        cell = grid_cell(m.latitude, m.longitude, g["lat_step"], g["lon_step"])
        if cell not in cells:
            cells.add(cell)
            names.append(path.stem)
            columns.append(complete_years(load_station(path)[cfg["variables"][0]]).resample("MS").mean())
    return names, np.column_stack(columns)


def simulate(x, noise, best, simulations, rng, batch=100):
    """Anomalies of simulated noise, (time, simulation, series), with the observed cross-correlation."""
    n, m = x.shape
    factors = [np.linalg.cholesky(toeplitz(arfima_acf(n, *noise.parameters[b]))) for b in best]
    white = np.column_stack([solve_triangular(f, x[:, j], lower=True) for j, f in enumerate(factors)])
    mix = np.linalg.cholesky(np.corrcoef(white.T))
    for start in range(0, simulations, batch):
        size = min(batch, simulations - start)
        e = rng.normal(size=(n, size, m)) @ mix.T
        y = np.stack([factors[j] @ e[:, :, j] for j in range(m)], axis=2).reshape(n, -1)
        yield anomalies(y).reshape(n, size, m)


def simulate_ratios(x, noise, best, simulations, rng):
    """Periodogram ratios of simulated noise, (simulation, harmonic, series)."""
    for y in simulate(x, noise, best, simulations, rng):
        ratio, _ = noise.fit(periodogram(y.reshape(len(y), -1)))
        yield ratio.reshape(-1, *y.shape[1:]).transpose(1, 0, 2)


def p_value(simulated: np.ndarray, observed: np.ndarray) -> np.ndarray:
    return (1 + (simulated >= observed).sum(axis=0)) / (len(simulated) + 1)


def run(names, means, simulations=5000, seed=42):
    n = len(means)
    x = anomalies(means)
    p = periodogram(x)
    k = np.arange(1, n // 2)
    days = np.floor(365.25 * n / 12 / k).astype(int)
    long = (k > 1) & (k < n // 12)                      # interannual, without the record length
    band = (days >= 2 * 365.25) & (days <= 7 * 365.25)
    t = np.arange(n) - (n - 1) / 2
    detrended = means - means.mean(axis=0) - np.outer(t, t @ (means - means.mean(axis=0)) / (t @ t))
    peaks, periods, bands, joint = [], [], [], []
    for model, d_values in MODELS.items():
        noise = Noise(n, d_values)
        ratio, best = noise.fit(p)
        sims = np.concatenate(list(simulate_ratios(x, noise, best, simulations, np.random.default_rng(seed))))
        local = p_value(sims, ratio)
        largest = p_value(sims[:, long].max(axis=1)[:, None], ratio)      # any interannual period
        # number of cells above their own 95% level, for each period
        level = np.quantile(sims, 0.95, axis=0)
        count, sim_count = (ratio > level).sum(axis=1), (sims > level).sum(axis=2)
        for i in np.where(long)[0]:
            periods.append({"model": model, "period_days": days[i], "cells_p<0.05": count[i],
                            "p_cells": p_value(sim_count[:, i], count[i]),
                            "p_any_period": p_value(sim_count[:, long].max(axis=1), count[i]),
                            "p_any_2_7_years": p_value(sim_count[:, band].max(axis=1), count[i])
                            if band[i] else np.nan})
            for j, name in enumerate(names):
                peaks.append({"model": model, "station": name, "period_days": days[i],
                              "magnitude_rank": 1 + (p[long, j] > p[i, j]).sum(), "ratio": ratio[i, j],
                              "p_local": local[i, j], "p_any_period": largest[i, j]})
        observed, simulated = ratio[band].mean(axis=0), sims[:, band].mean(axis=1)
        limit = np.quantile(simulated, 0.95, axis=0)
        joint.append({"model": model, "cells_p<0.05": (observed > limit).sum(),
                      "p_cells": p_value((simulated > limit).sum(axis=1), (observed > limit).sum())})
        # annual and semiannual cycles: exponential law of the ratio, no simulation needed
        full = periodogram(detrended)
        background = p / ratio
        for j, name in enumerate(names):
            phi, d = noise.parameters[best[j]]
            row = {"model": model, "station": name, "phi": phi, "d": d, "ratio_2_7_years": observed[j],
                   "p_2_7_years": p_value(simulated[:, j], observed[j])}
            for label, harmonic in (("annual", n // 12), ("semiannual", n // 6)):
                i = harmonic - 1
                near = background[[i - 1, i + 1], j].mean()       # the ratio at i itself is zero
                row[f"p_{label}"] = np.exp(-full[i, j] / near)
            bands.append(row)
    return tuple(pd.DataFrame(r) for r in (peaks, periods, bands, joint))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=ROOT / "config/paper.yaml")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--simulations", type=int, default=5000)
    args = ap.parse_args()
    cfg = load_config(args.config, root=ROOT)
    out = args.output or cfg.output_dir / "article"
    out.mkdir(parents=True, exist_ok=True)
    tables = run(*monthly_means(cfg), args.simulations)
    for table, file in zip(tables, ("fft_peaks", "fft_periods", "fft_band", "fft_band_joint")):
        table.round(4).to_csv(out / f"{file}.csv", index=False)
    print(tables[1][tables[1].period_days > 700].round(4).to_string(index=False))
    print(tables[2].round(4).to_string(index=False))
    print(tables[3].round(4).to_string(index=False))
