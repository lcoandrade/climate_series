"""Checks of the ENSO comparison between stations and POWER, on synthetic series with gaps."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import toeplitz

from climate_series.trends import arfima_acf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/station_comparison")]
from climate_indices import read_oni  # noqa: E402
from enso_inamhi import analyze, region, surrogates  # noqa: E402
from extract_inamhi_yearbooks import coordinates  # noqa: E402

INDEX = surrogates(read_oni(ROOT / "data/indices/oni.ascii.txt"), 400)
CHOL = np.linalg.cholesky(toeplitz(arfima_acf(240, 0.6, 0)))
REGIONS = ["Coast"] * 4 + ["Sierra"] * 4


def noise(seed):
    rng = np.random.default_rng(seed)
    x = 0.3 * CHOL @ rng.normal(size=(240, 8)) + 2 * np.sin(2 * np.pi * np.arange(240) / 12)[:, None]
    x[rng.random(x.shape) < 0.1] = np.nan
    return x


def test_false_positive_rate_with_gaps():
    p = [analyze(noise(s), noise(100 + s), REGIONS, INDEX)[0].station_p for s in range(12)]
    assert 0.01 < (np.concatenate(p) < 0.05).mean() < 0.12


def test_known_responses_and_their_difference():
    lag = {"Coast": 1, "Sierra": 2}
    signal = np.column_stack([INDEX[12 - lag[g]:252 - lag[g], 0] for g in REGIONS])
    table, regions, _ = analyze(noise(1) + 0.3 * signal, noise(2) + 0.6 * signal, REGIONS, INDEX)
    r = regions.set_index("region").loc[["Coast", "Sierra"]]
    assert np.allclose(r.station_slope, 0.3, atol=0.08) and np.allclose(r.power_slope, 0.6, atol=0.08)
    assert (r.difference_p < 0.05).all() and (table.station_p_fdr < 0.05).all()


def test_regions():
    assert region(-90.3, 194) == "Galapagos" and region(-78.5, 2812) == "Sierra"
    assert region(-79.9, 6) == "Coast" and region(-77.9, 960) == "Amazon"
    assert region(-79.6, 1100) == "Coast" and region(-79.6, 1100, limit=1000) == "Sierra"


def test_station_list_of_the_yearbooks():
    lines = ["  M9991  NAME (OTHER)  CO 210  4° 30' 0\"S  79° 15' 0\"W  1672 11 INAMHI 74 118",
             "  M9992  NAME  PV  20  0° 15' 0\"N  78° 0' 36\"W  6 10 INAMHI 119"]
    table = coordinates(["\n".join(lines), lines[0].replace("1672", "9")])
    assert np.allclose(table[["latitude", "longitude", "elevation"]], [[-4.5, -79.25, 1672], [0.25, -78.01, 6]])
