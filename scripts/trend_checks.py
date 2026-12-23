"""Checks of the trend tests of the revised article.

    uv run python scripts/trend_checks.py [--config FILE] [--output DIR] [--simulations N]

- Step of 2002: Hurst, DFA and the ARFIMA(1, d, 0) trend test with a change of
  level in January 2002 in the regression, for the distinct grid cells. Nueva
  Loja has a second one in January 2008. Both dates were found in the data.
- False positives: share of simulated series of 40 years without trend in
  which each test gives p < 0.05, for noise with short and with long memory.

Outputs: sensitivity_step_2002.csv and trend_false_positives.csv.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import toeplitz

from climate_series.config import load_config
from climate_series.io import load_variable
from climate_series.memory import long_term_memory
from climate_series.trends import ar1_trend, arfima_acf, arfima_trend, complete_years, fgn_trend

ROOT = Path(__file__).resolve().parents[1]
STEPS = {"nueva_loja": (2002, 2008)}
NOISE = [(0.7, 0.0), (0.8, 0.0), (0.7, 0.1), (0.1, 0.4), (0.1, 0.49)]      # phi, d
MONTHS = np.arange(480) / 120                                              # decades


def step_check(path: Path, seed: int = 42) -> dict:
    series = load_variable(path, "T2M").T2M
    steps = STEPS.get(path.stem, (2002,))
    t = (series.index - series.index[0]).days.to_numpy()
    w = 2 * np.pi * t / 365.2425
    after = [(series.index.year >= y).astype(float) for y in steps]
    design = np.column_stack([np.ones(len(t)), t / 3652.4, *after]
                             + [f(k * w) for k in (1, 2, 3) for f in (np.sin, np.cos)])
    x = series.to_numpy(float)
    b = np.linalg.lstsq(design, x, rcond=None)[0]
    memory = long_term_memory(x - design @ b, seed=seed).summary

    s = complete_years(series)
    monthly = s.groupby([s.index.year, s.index.month]).mean()
    year, month = (monthly.index.get_level_values(i).to_numpy() for i in (0, 1))
    y = (monthly - monthly.groupby(month).transform("mean")).to_numpy()
    fit = arfima_trend(y, (year + (month - 0.5) / 12) / 10, [(year >= k).astype(float) for k in steps])
    return {"station": path.stem, **memory, "step_daily": b[2], "phi": fit["params"][0], "d": fit["params"][1],
            "trend": fit["slope"], "ci_low": fit["slope"] - 1.96 * fit["se"],
            "ci_high": fit["slope"] + 1.96 * fit["se"], "p_long": fit["p"]}


def rejections(seed: int, phi: float, d: float) -> list[bool]:
    """Tests with p < 0.05 in one simulated series without trend."""
    chol = np.linalg.cholesky(toeplitz(arfima_acf(len(MONTHS), phi, d)))
    y = chol @ np.random.default_rng(seed).normal(size=len(MONTHS))
    return [test(y, MONTHS)["p"] < 0.05 for test in (ar1_trend, arfima_trend, fgn_trend)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=ROOT / "config/paper.yaml")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--simulations", type=int, default=400)
    args = ap.parse_args()
    cfg = load_config(args.config, root=ROOT)
    out = args.output or cfg.output_dir / "article"
    out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(cfg.resolve(cfg["stations_table"])).drop_duplicates("grid_cell")
    with ProcessPoolExecutor() as pool:
        steps = pd.DataFrame(pool.map(step_check, [cfg.data_dir / f"{s}.csv" for s in cells.station]))
        steps.round(4).to_csv(out / "sensitivity_step_2002.csv", index=False)
        print(steps.round(3).to_string(index=False))
        rows = []
        for phi, d in NOISE:
            r = np.array(list(pool.map(partial(rejections, phi=phi, d=d), range(args.simulations), chunksize=5)))
            rows.append([phi, d, args.simulations, *r.mean(axis=0)])
    rates = pd.DataFrame(rows, columns=["phi", "d", "simulations", "ar1", "arfima", "fgn"])
    rates.round(4).to_csv(out / "trend_false_positives.csv", index=False)
    print(rates.round(3).to_string(index=False))
