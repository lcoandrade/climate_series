"""False positives of the trend tests in series of the size and with the gaps of a station.

    uv run --group stations python scripts/station_comparison/station_checks.py [--station M0102] [--simulations 200]

Simulates monthly series without trend, with short memory (AR(1), phi = 0.7) and
long memory (ARFIMA(1, d, 0), phi = 0.1 and d = 0.45), over 1994-2021 and keeps
only the months observed at the station. Prints the fraction of the series in
which each test of ``climate_series.trends`` rejects the absence of trend at the
5% level. Needs the prepared daily data of INAMHI, for the gaps.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from common import YEARBOOKS
from compare_inamhi_daily import MONTHS, join, load_daily, monthly_means, yearbook_means
from scipy.linalg import toeplitz

from climate_series.trends import ar1_trend, arfima_acf, arfima_trend

NOISES = {"short memory": (0.7, 0.0), "long memory": (0.1, 0.45)}


def rejected(seed: int, phi: float, d: float, at: np.ndarray) -> tuple[bool, bool]:
    chol = np.linalg.cholesky(toeplitz(arfima_acf(len(MONTHS), phi, d)))
    y = (chol @ np.random.default_rng(seed).normal(size=len(MONTHS)))[at]
    month = at % 12
    y = y - np.array([y[month == m].mean() for m in range(12)])[month]
    return tuple(f(y, at / 120, at=at)["p"] < 0.05 for f in (ar1_trend, arfima_trend))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--station", default="M0102", help="default: El Angel, the long series with the most missing months")
    ap.add_argument("--simulations", type=int, default=200)
    args = ap.parse_args()
    monthly = join(monthly_means(load_daily()[0]), yearbook_means(pd.read_csv(YEARBOOKS / "inamhi_monthly.csv")))
    at = np.where(monthly[args.station].notna())[0]
    with ProcessPoolExecutor() as pool:
        for name, (phi, d) in NOISES.items():
            r = np.mean(list(pool.map(partial(rejected, phi=phi, d=d, at=at), range(args.simulations))), axis=0)
            print(f"{name}: AR(1) test {r[0]:.1%}, ARFIMA test {r[1]:.1%}")


if __name__ == "__main__":
    main()
