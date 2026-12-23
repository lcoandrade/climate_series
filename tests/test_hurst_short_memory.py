"""Checks of the test of the Hurst and DFA exponents against short-memory noise."""
import sys
from pathlib import Path

import nolds
import numpy as np
from scipy.signal import lfilter

from climate_series.memory import long_term_memory, remove_cycle_and_trend, subseries_sizes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hurst_short_memory import exponents, fit_ar, fluctuations, simulate  # noqa: E402

DAYS = np.arange(5000)


def ar(coefficients, n=5000, seed=0):
    return lfilter([1], np.r_[1, -np.array(coefficients)], np.random.default_rng(seed).normal(size=n + 500))[500:]


def test_fluctuations_are_those_of_nolds():
    x = ar([0.7])
    sizes = subseries_sizes(len(x))[1][-1]
    expected = nolds.dfa(x, nvals=sizes, fit_trend="poly", fit_exp="poly", debug_data=True)[1]
    log_sizes, log_f = fluctuations(x, sizes)
    assert np.allclose(log_sizes, expected[0])
    # a line fits 2-day boxes exactly, so that point is only rounding error, which RANSAC discards
    assert np.allclose(log_f[1:], expected[1][1:]) and max(log_f[0], expected[1][0]) < -30


def test_exponents_are_those_of_the_pipeline():
    x = ar([0.7]) + 3 * np.sin(2 * np.pi * DAYS / 365.2425) + 1e-4 * DAYS
    expected = long_term_memory(remove_cycle_and_trend(x, DAYS), seed=42)
    assert np.allclose(exponents(x, DAYS), [expected.hurst_rs, expected.alpha_dfa])


def test_autoregressive_fit():
    x = ar([0.6, 0, 0.2], n=20000)
    c, e = fit_ar(x, 10)
    assert len(c) == 3 and np.allclose(c, [0.6, 0, 0.2], atol=0.03)
    assert len(e) == len(x) - 10 and abs(e.mean()) < 1e-12 and abs(e.std() - 1) < 0.03
    assert len(fit_ar(x, 1)[0]) == 1


def test_simulations_keep_the_model_and_the_correlation_between_cells():
    common, own = np.random.default_rng(1).normal(size=(2, 5000))
    residuals = np.array([common, 0.8 * common + 0.6 * own])
    coefficients = [np.array([0.7]), np.array([0.7])]
    first = simulate((3, coefficients, residuals, DAYS))
    again = simulate((3, coefficients, residuals, DAYS))
    other = simulate((4, coefficients, residuals, DAYS))
    assert first[0].shape == (2, 2, len(subseries_sizes(5000)[0])) and first[1].shape == (2,)
    assert np.array_equal(first[0], again[0]) and not np.array_equal(first[0], other[0])
    # identical residuals give identical exponents in the two cells
    same = simulate((3, coefficients, residuals[[0, 0]], DAYS))[0]
    assert np.array_equal(same[0], same[1])
