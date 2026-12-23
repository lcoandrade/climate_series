"""Figures produced for each station."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .decomposition import TrendResult  # noqa: E402
from .spectral import Spectrum  # noqa: E402


def _save(fig, path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=fmt)
    plt.close(fig)


def series(data: pd.DataFrame, variable: str, station: str, path: Path, fmt: str) -> None:
    fig, ax = plt.subplots()
    ax.plot(data[variable], color="b", linewidth=1, label=variable)
    ax.set(xlabel="Year", ylabel=variable, title=station)
    ax.grid()
    ax.legend()
    _save(fig, path, fmt)


def monthly(data: pd.DataFrame, variable: str, path: Path, fmt: str) -> None:
    """Daily values of each month of all years, with the mean by day of month."""
    fig, axs = plt.subplots(4, 3, figsize=(15, 15))
    mean = data.groupby(["MONTH", "DAY"])[variable].mean().unstack()
    for i, month in enumerate(range(1, 13)):
        ax = axs[i // 3, i % 3]
        sub = data[data.MONTH == month]
        ax.plot(sub.DAY, sub[variable], color="C0", alpha=0.1, label=variable)
        ax.plot(mean.loc[month], color="b", label=f"Mean {variable}")
        ax.set_title(f"Month {month}")
        ax.legend()
    fig.tight_layout()
    _save(fig, path, fmt)


def yearly(data: pd.DataFrame, variable: str, path: Path, fmt: str) -> None:
    """Daily values of each year by month, with the monthly mean."""
    years = data["YEAR"].unique()
    ncols = 3
    nrows = -(-len(years) // ncols)  # ceiling division, so that every year is shown
    fig, axs = plt.subplots(nrows, ncols, figsize=(15, max(5, 15 * nrows / 13)), squeeze=False)
    axs = axs.flatten()
    for ax in axs[len(years):]:
        ax.set_visible(False)
    mean = data.groupby(["YEAR", "MONTH"])[variable].mean().unstack()
    for i, year in enumerate(years):
        sub = data[data.YEAR == year]
        axs[i].plot(sub.MONTH, sub[variable], color="C0", alpha=0.1, label=variable)
        axs[i].plot(mean.loc[year], color="b", label=f"Mean {variable}")
        axs[i].set_title(f"Year {year}")
        axs[i].legend()
    fig.tight_layout()
    _save(fig, path, fmt)


def fft_spectrum(spec: Spectrum, variable: str, station: str, path: Path, fmt: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(spec.periods, spec.magnitude)
    ax.set(title=f"Fourier spectrum of {variable} ({station})",
           xlabel="Period (days)", ylabel="Magnitude")
    ax.grid()
    _save(fig, path, fmt)


def mstl(trend: TrendResult, path: Path, fmt: str) -> None:
    plt.rcParams["figure.figsize"] = [14, 10]
    fig = trend.decomposition.plot()
    _save(fig, path, fmt)


def regression(trend: TrendResult, variable: str, station: str, path: Path, fmt: str) -> None:
    """MSTL trend and its regression line. The p-value of this regression is not
    shown, because the MSTL trend is a smooth curve (see ``trends.py``)."""
    y = trend.decomposition.trend.to_numpy()
    x = np.arange(len(y))
    label = (f"linear regression:\nSlope:{trend.slope_per_day:.2e}\nR-value:{trend.rvalue:.2e}")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, x * trend.slope_per_day + trend.intercept, color="r", label=label)
    ax.plot(x, y, color="b", label="Trend")
    ax.set(title=f"Trend's linear regression ({station})", xlabel="Days", ylabel=variable)
    ax.legend()
    _save(fig, path, fmt)


def exponents(x, y, method: str, xlabel: str, station: str, path: Path, fmt: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, y, label=method)
    ax.set(title=f"{method} ({station})", xlabel=xlabel, ylabel="Exponent")
    ax.legend()
    _save(fig, path, fmt)
