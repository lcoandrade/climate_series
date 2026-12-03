"""Identification of dominant periods with the fast Fourier transform."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft


@dataclass
class Spectrum:
    periods: np.ndarray     # in samples (days)
    magnitude: np.ndarray


def spectrum(x: np.ndarray) -> Spectrum:
    """Magnitude of the real FFT of ``x`` as a function of period."""
    coef = fft.rfft(np.asarray(x, dtype=float))
    with np.errstate(divide="ignore"):
        periods = 1.0 / fft.rfftfreq(len(x))
    return Spectrum(periods=periods, magnitude=np.abs(coef))


def dominant_periods(x: np.ndarray, n: int = 5) -> list[int]:
    """The ``n`` periods with the largest FFT magnitude, in days.

    The zero frequency is discarded, periods are truncated to integers, duplicates
    and the period equal to the series length are removed. For this reason
    the list may contain fewer than ``n`` elements.
    """
    s = spectrum(x)
    order = np.argsort(s.magnitude)[::-1]
    order = order[order != 0][:n]
    out: list[int] = []
    for p in np.abs(s.periods[order]):
        value = int(p)
        if value not in out and value != len(x):
            out.append(value)
    return out
