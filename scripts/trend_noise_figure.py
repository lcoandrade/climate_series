"""Figure that explains the trend tests: short and long memory, without any real data.

    uv run python scripts/trend_noise_figure.py [--output FILE]

Simulates 40 years of monthly noise without trend, with AR(1) (phi = 0.6) and
ARFIMA(1, d, 0) (phi = 0.1, d = 0.45) memory and the same standard deviation
(0.5 degC). Shows, for each noise, the series whose fitted slope is at the limit
that 95% of the slopes do not exceed in absolute value, the autocorrelation and
the distribution of the slopes that a straight line fits by chance.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import toeplitz

from climate_series.trends import arfima_acf

ROOT = Path(__file__).resolve().parents[1]
MONTHS, SERIES, SD, SEED = 480, 5000, 0.5, 42
NOISES = {"AR(1), short memory": (0.6, 0.0, "#0072B2"), "ARFIMA(1,d,0), long memory": (0.1, 0.45, "#D55E00")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=ROOT / "results/paper/article/trend_noise.png")
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    white = np.random.default_rng(SEED).normal(size=(MONTHS, SERIES))
    years = np.arange(MONTHS) / 12
    decades = (years - years.mean()) / 10
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(6.9, 4.5), layout="constrained")
    for ax, letter, (label, (phi, d, color)) in zip(axs[0], "ab", NOISES.items()):
        acf = arfima_acf(MONTHS, phi, d)
        acf = acf / acf[0]
        noise = SD * np.linalg.cholesky(toeplitz(acf)) @ white
        slopes = decades @ noise / (decades @ decades)
        limit = np.quantile(np.abs(slopes), 0.95)
        print(f"{label}: 95% of the slopes within {limit:.3f} degC per decade")
        k = np.abs(slopes - limit).argmin()
        shown = noise[:, k] - noise[:, k].mean()
        ax.plot(years, shown, color=color, lw=0.6, alpha=0.75)
        ax.plot(years, slopes[k] * decades, color="0.1", lw=1.6)
        ax.set_title(f"({letter}) {label}", loc="left", fontsize=8.5)
        ax.set(xlabel="Year", ylabel="Anomaly (°C)", ylim=(-2, 2), xlim=(0, 40))
        ax.text(0.98, 0.03, f"fitted line: {slopes[k]:+.2f} °C per decade", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5)
        axs[1, 0].plot(np.arange(61), acf[:61], color=color, lw=1.8)
        axs[1, 1].hist(slopes, np.arange(-0.4, 0.401, 0.02), density=True, histtype="step", color=color, lw=1.5)
    axs[1, 0].text(9, 0.05, "AR(1)", fontsize=8)
    axs[1, 0].text(30, 0.68, "ARFIMA(1,d,0)", fontsize=8)
    axs[1, 0].axhline(0, color="0.6", lw=0.7)
    axs[1, 0].set_title("(c) Autocorrelation", loc="left", fontsize=8.5)
    axs[1, 0].set(xlabel="Lag (months)", ylabel="Autocorrelation", xlim=(0, 60), ylim=(-0.05, 1.02))
    axs[1, 1].text(0.08, 5.3, "AR(1)", fontsize=8)
    axs[1, 1].text(0.17, 1.3, "ARFIMA(1,d,0)", fontsize=8)
    axs[1, 1].set_title("(d) Slopes fitted to series without trend", loc="left", fontsize=8.5)
    axs[1, 1].set(xlabel="Slope (°C per decade)", ylabel="Density", xlim=(-0.4, 0.4))
    fig.savefig(args.output, dpi=300)


if __name__ == "__main__":
    main()
