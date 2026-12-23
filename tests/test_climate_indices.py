"""Checks of the lagged comparison with ENSO and the PDO."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import toeplitz

from climate_series.trends import arfima_acf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from climate_indices import lagged, read_oni, read_pdo  # noqa: E402
from climate_indices import test as lag_test  # noqa: E402

lag_test.__test__ = False          # it is a function of the script, not a test
INDICES = {"ONI": lagged(read_oni(ROOT / "data/indices/oni.ascii.txt")),
           "PDO": lagged(read_pdo(ROOT / "data/indices/ersst.v5.pdo.dat"))}
CHOL = np.linalg.cholesky(toeplitz(arfima_acf(480, 0.75, 0)))


def noise(seed, cells=8):
    return CHOL @ np.random.default_rng(seed).normal(size=(480, cells))


def test_index_files_are_read_at_the_right_month():
    oni = read_oni(ROOT / "data/indices/oni.ascii.txt")
    pdo = read_pdo(ROOT / "data/indices/ersst.v5.pdo.dat")
    assert oni["1997-12"] == 2.37                          # NDJ 1997
    assert pdo["1984-01"] == 1.42 and pdo["2023-12"] == -1.66


def test_false_positive_rate():
    rates = []
    for seed in range(12):
        rows, _, _ = lag_test(list("abcdefgh"), noise(seed), INDICES, 200, seed)
        rates.append((rows[rows.model == "AR(1)"].p < 0.05).mean())
    assert 0.01 < np.mean(rates) < 0.11


def test_a_known_response_is_recovered():
    means = noise(1) * 0.3 + 0.5 * INDICES["ONI"][:, [3]]
    rows, joint, _ = lag_test(list("abcdefgh"), means, INDICES, 200)
    alone = rows[(rows["index"] == "ONI") & (rows.removed == "")]
    assert alone.lag_months.between(2, 4).all() and (alone.p_fdr < 0.05).all()
    assert abs(alone.degC_per_unit.mean() - 0.5) < 0.1
    # the correlation of the PDO comes only from its relation with ENSO
    pdo = joint[(joint["index"] == "PDO") & (joint.removed == "ONI")]
    assert (pdo["p_fdr<0.05"] <= 1).all()
