"""Test of the Hurst R/S and DFA exponents against short-memory noise.

    uv run python scripts/hurst_short_memory.py [--config FILE] [--output DIR] [--simulations N]

Persistent series can come from a process with only short memory, such as an
autoregressive one, whose exponents tend to 0.5 at large scales but exceed it
in finite samples. For each cell, two autoregressive models are fitted to the
daily series without annual cycle and linear trend:

- AR(1);
- AR(p), with the order p up to 60 days chosen by the BIC.

Series are simulated with the fitted models and go through the same steps as
the data: removal of the annual cycle and trend, and the exponents of Equation
(3) for i = 3 (sizes 512 to 4096 days) to 11 (2 to 4096 days). The innovations are
the residuals of the fits, drawn for the same days in all cells, which
preserves their distribution and the correlation between cells. The p-value
is one-sided: the share of simulations with an exponent at least as large as
the observed one. The number of cells with p < 0.05 is compared with that of
the simulations.

Outputs: hurst_short_memory.csv (by cell, method and level) and
hurst_short_memory_count.csv (number of cells with p < 0.05).
"""
from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nolds
import numpy as np
import pandas as pd
from nolds.measures import expected_rs, poly_fit
from scipy.signal import lfilter

from climate_series.config import load_config
from climate_series.io import load_variable
from climate_series.memory import remove_cycle_and_trend, subseries_sizes

ROOT = Path(__file__).resolve().parents[1]
MAX_ORDER = 60
BURN_IN = 1000
SEED = 42


def load(cfg) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Names, daily T2M (one row per distinct grid cell) and time in days."""
    cells = pd.read_csv(cfg.resolve(cfg["stations_table"])).drop_duplicates("grid_cell")
    series = [load_variable(cfg.data_dir / f"{s}.csv", "T2M").T2M for s in cells.station]
    index = series[0].index
    if any(not s.index.equals(index) for s in series):
        raise ValueError("The cells must have the same days")
    return list(cells.station), np.array([s.to_numpy(float) for s in series]), (index - index[0]).days.to_numpy()


def fluctuations(x: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log F(n) of the DFA as in nolds (order 1, half-overlapping windows), without loops over windows."""
    walk = np.cumsum(x - x.mean())
    f = []
    for n in sizes:
        d = np.lib.stride_tricks.sliding_window_view(walk, n)[np.arange(0, len(walk) - n, n // 2)]
        t = np.arange(n) - (n - 1) / 2
        d = d - d.mean(axis=1, keepdims=True)
        res = d - np.outer(d @ t / (t @ t), t)
        f.append(np.sqrt((res ** 2).sum(axis=1).mean() / n))
    return np.log(sizes), np.log(f)


def exponents(x: np.ndarray, days: np.ndarray, seed: int = SEED) -> np.ndarray:
    """R/S (first row) and DFA (second row) exponents for each level i."""
    x = remove_cycle_and_trend(x, days)
    levels, subsets = subseries_sizes(len(x))
    sizes = subsets[-1]
    rs = nolds.hurst_rs(x, nvals=sizes, fit="poly", debug_data=True)[1][1]
    rs = rs - np.log([expected_rs(n) for n in sizes])      # correction of Anis and Lloyd, as in nolds
    lx, lf = fluctuations(x, sizes)
    out = np.empty((2, len(levels)))
    for k, s in enumerate(subsets):
        m = len(s)
        out[0, k] = np.polyfit(lx[-m:], rs[-m:], 1)[0] + 0.5
        np.random.seed(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[1, k] = poly_fit(lx[-m:], lf[-m:], 1, fit="RANSAC")[0]
    return out


def fit_ar(x: np.ndarray, max_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares AR coefficients, order by BIC, and the residuals padded to len(x)."""
    n = len(x)
    lags = np.column_stack([x[max_order - k:n - k] for k in range(1, max_order + 1)])
    y = x[max_order:]
    best = None
    for p in range(1, max_order + 1):
        c = np.linalg.lstsq(lags[:, :p], y, rcond=None)[0]
        e = y - lags[:, :p] @ c
        bic = len(y) * np.log(e @ e / len(y)) + p * np.log(len(y))
        if best is None or bic < best[0]:
            best = (bic, c)
    c = best[1]
    e = lfilter(np.r_[1, -c], 1, x)[max_order:]
    return c, e - e.mean()


def monthly_r1(x: np.ndarray) -> float:
    """Lag-1 autocorrelation of 30-day means."""
    m = x[: len(x) // 30 * 30].reshape(-1, 30).mean(axis=1)
    return np.corrcoef(m[1:], m[:-1])[0, 1]


def simulate(args) -> tuple[np.ndarray, np.ndarray]:
    seed, coefs, res, days = args
    rng = np.random.default_rng([SEED, seed])
    n = len(days)
    draw = rng.integers(0, res.shape[1], n + BURN_IN)
    ex, r1 = [], []
    for c, e in zip(coefs, res):
        s = lfilter([1], np.r_[1, -c], e[draw])[BURN_IN:]
        ex.append(exponents(s, days))
        r1.append(monthly_r1(remove_cycle_and_trend(s, days)))
    return np.array(ex), np.array(r1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=ROOT / "config/paper.yaml")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--simulations", type=int, default=1000)
    args = ap.parse_args()
    cfg = load_config(args.config, root=ROOT)
    out = args.output or cfg.output_dir / "article"
    out.mkdir(parents=True, exist_ok=True)
    n_sim = args.simulations
    names, raw, days = load(cfg)
    x = np.array([remove_cycle_and_trend(v, days) for v in raw])
    obs = np.array([exponents(v, days) for v in x])
    levels = subseries_sizes(len(days))[0]
    rows, field = [], []
    for name, pmax in (("AR(1)", 1), ("AR(p)", MAX_ORDER)):
        fits = [fit_ar(v, pmax) for v in x]
        m = min(len(e) for _, e in fits)
        res = np.array([e[-m:] for _, e in fits])
        with ProcessPoolExecutor() as pool:
            sims = list(pool.map(simulate, [(k, [c for c, _ in fits], res, days) for k in range(n_sim)],
                                 chunksize=5))
        ex, r1 = np.array([s[0] for s in sims]), np.array([s[1] for s in sims])
        for q, method in enumerate(("R/S", "DFA")):
            for l, i in enumerate(levels):
                z, o = ex[:, :, q, l], obs[:, q, l]
                p = (1 + (z >= o).sum(axis=0)) / (n_sim + 1)
                count = int((p < 0.05).sum())
                rank = z.argsort(axis=0).argsort(axis=0)          # 0 = smallest
                null = ((n_sim - rank) / n_sim <= 0.05).sum(axis=1)
                field.append(dict(model=name, method=method, level=int(i), cells=count,
                                  expected_95=float(np.quantile(null, 0.95)),
                                  p_count=(1 + (null >= count).sum()) / (n_sim + 1)))
                for j, cell in enumerate(names):
                    lo, med, hi = np.quantile(z[:, j], (0.025, 0.5, 0.975))
                    rows.append(dict(cell=cell, model=name, order=len(fits[j][0]), method=method,
                                     level=int(i), observed=o[j], null_median=med, null_low=lo,
                                     null_high=hi, p=p[j], r1_month_obs=monthly_r1(x[j]),
                                     r1_month_null=np.median(r1[:, j])))
    pd.DataFrame(rows).round(4).to_csv(out / "hurst_short_memory.csv", index=False)
    f = pd.DataFrame(field).round(4)
    f.to_csv(out / "hurst_short_memory_count.csv", index=False)
    print(f.to_string())


if __name__ == "__main__":
    main()
