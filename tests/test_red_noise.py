"""Checks of the red-noise test of the FFT peaks on synthetic series."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import toeplitz

from climate_series.trends import arfima_acf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fft_red_noise import run  # noqa: E402

N, CELLS = 480, 8


def series(seed, phi=0.7, d=0.0, amplitude=0.0, period=N / 11):
    rng = np.random.default_rng(seed)
    noise = np.linalg.cholesky(toeplitz(arfima_acf(N, phi, d))) @ rng.normal(size=(N, CELLS))
    t = np.arange(N)
    year = 3 * np.sin(2 * np.pi * t / 12)
    return noise + (year + amplitude * np.sin(2 * np.pi * t / period))[:, None]


def test_false_positive_rate():
    local, largest = [], []
    for seed in range(6):
        peaks = run(list("abcdefgh"), series(seed), 300, seed)[0]
        ar = peaks[peaks.model == "AR(1)"]
        local.append((ar.p_local < 0.05).mean())
        largest.append((ar.groupby("station").p_any_period.min() < 0.05).mean())
    assert 0.02 < np.mean(local) < 0.08
    assert np.mean(largest) < 0.15


def test_a_real_oscillation_is_found():
    peaks, periods, band, _ = run(list("abcdefgh"), series(0, amplitude=2.0), 300)
    at_peak = peaks[peaks.period_days == 1328]
    assert (at_peak.p_local < 0.05).all()
    assert (periods[periods.period_days == 1328].p_any_period < 0.05).all()
    assert (band.p_annual < 0.001).all() and (band.p_semiannual > 0.001).all()
