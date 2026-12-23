"""Checks of the trend test with steps and of the simulations without trend."""
import sys
from pathlib import Path

import numpy as np

from climate_series.trends import arfima_trend

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from trend_checks import MONTHS, rejections  # noqa: E402


def test_step_is_separated_from_the_trend():
    noise = np.random.default_rng(0).normal(0, 0.3, len(MONTHS))
    step = (MONTHS >= 1.8).astype(float)
    y = noise + step
    assert arfima_trend(y, MONTHS)["slope"] > 0.2
    assert abs(arfima_trend(y, MONTHS, [step])["slope"]) < 0.1


def test_rejections_are_reproducible():
    first = rejections(3, 0.7, 0.0)
    assert len(first) == 3 and first == rejections(3, 0.7, 0.0)
