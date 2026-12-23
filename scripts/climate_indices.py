"""Lagged relation of the temperature with ENSO (ONI) and the PDO.

    uv run python scripts/climate_indices.py [--config FILE] [--output DIR] [--simulations N]

Monthly anomalies of 1984-2023, without annual cycle and linear trend, are
correlated with each index 0 to 12 months earlier. The statistic is the
largest absolute correlation over the lags. Its p-value comes from noise
simulated with the autocorrelation of each series (AR(1) and ARFIMA(1, d, 0),
see fft_red_noise.py) and the observed correlation between series, with the
observed index. It therefore accounts for the choice of the lag. p_fdr also
accounts for the number of cells (Benjamini-Hochberg).

The two indices are correlated with each other, so each one is also tested
after removing the other, at its best lag, from both the temperature and the
index. The tests are repeated on the mean of the cells of each region.
Finally, the red-noise test of the FFT is repeated on the residuals of the
regression on the ONI.

Outputs: indices_cells.csv, indices_regions.csv, indices_joint.csv,
indices_lags.csv and fft_periods_without_enso.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fft_red_noise import MODELS, Noise, anomalies, monthly_means, p_value, periodogram, run, simulate
from statsmodels.stats.multitest import multipletests

from climate_series.config import load_config

ROOT = Path(__file__).resolve().parents[1]
LAGS = np.arange(13)
FIRST, LAST = "1984-01", "2023-12"


def read_oni(path: Path) -> pd.Series:
    """Oceanic Nino Index, a 3-month mean assigned to its central month."""
    d = pd.read_csv(path, sep=r"\s+")
    seasons = "DJF JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ".split()
    month = d.SEAS.map({s: i + 1 for i, s in enumerate(seasons)})
    return pd.Series(d.ANOM.to_numpy(), pd.PeriodIndex.from_fields(year=d.YR, month=month, freq="M"))


def read_pdo(path: Path) -> pd.Series:
    d = pd.read_csv(path, sep=r"\s+", skiprows=1, index_col=0)
    s = d.stack()
    s.index = pd.period_range(f"{d.index[0]}-01", periods=len(s), freq="M")
    return s[s < 90]


def lagged(index: pd.Series) -> np.ndarray:
    """Anomalies of the index, one column for each lag. The index leads the temperature."""
    months = pd.period_range(FIRST, LAST, freq="M")
    return anomalies(np.column_stack([index.reindex(months - lag).to_numpy() for lag in LAGS]))


def remove(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Residuals of the columns of ``x`` regressed on the series ``z``. All have zero mean."""
    return x - np.multiply.outer(z, np.tensordot(z, x, axes=(0, 0)) / (z @ z))


def correlation(x: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Correlation of each lag (first axis of the result) with each series of ``x``."""
    return np.tensordot(index / np.linalg.norm(index, axis=0), x, axes=(0, 0)) / np.linalg.norm(x, axis=0)


def test(names, means, indices, simulations=5000, seed=42):
    """Tables by series, by number of significant series, and by lag."""
    x = anomalies(means)
    rows, joint, lags = [], [], []
    best = {k: np.abs(correlation(x, v)).argmax(axis=0) for k, v in indices.items()}
    # each statistic: index tested, and index removed (or None)
    cases = [(a, b) for a in indices for b in (None, *(k for k in indices if k != a))]

    def statistic(y, a, b, j):
        if b is None:
            return correlation(y, indices[a])
        z = indices[b][:, best[b][j]]
        return correlation(remove(y, z), remove(indices[a], z))

    observed = {c: np.column_stack([statistic(x[:, [j]], *c, j) for j in range(x.shape[1])]) for c in cases}
    for model, d_values in MODELS.items():
        noise = Noise(len(x), d_values)
        _, parameters = noise.fit(periodogram(x))
        sims = {c: [] for c in cases}
        for y in simulate(x, noise, parameters, simulations, np.random.default_rng(seed)):
            for c in cases:
                sims[c].append(np.column_stack([np.abs(statistic(y[:, :, j], *c, j)).max(axis=0)
                                                for j in range(x.shape[1])]))
        for c in cases:
            r, null = observed[c], np.concatenate(sims[c])
            lag = np.abs(r).argmax(axis=0)
            top = r[lag, np.arange(r.shape[1])]
            p = p_value(null, np.abs(top))
            limit = np.quantile(null, 0.95, axis=0)
            count = (np.abs(top) > limit).sum()
            label = {"model": model, "index": c[0], "removed": c[1] or ""}
            joint.append({**label, "series": len(names), "p<0.05": count,
                          "p_fdr<0.05": (multipletests(p, method="fdr_bh")[1] < 0.05).sum(),
                          "p_joint": p_value((null > limit).sum(axis=1), count)})
            for j, (name, q) in enumerate(zip(names, multipletests(p, method="fdr_bh")[1])):
                z = indices[c[0]][:, lag[j]]
                y = x[:, j]
                if c[1]:
                    other = indices[c[1]][:, best[c[1]][j]]
                    y, z = remove(y, other), remove(z, other)
                rows.append({**label, "series": name, "lag_months": LAGS[lag[j]], "r": top[j],
                             "degC_per_unit": z @ y / (z @ z), "p": p[j], "p_fdr": q})
    for (a, b), r in observed.items():
        if b is None:
            lags += [{"index": a, "series": n, "lag_months": lag, "r": r[i, j]}
                     for i, lag in enumerate(LAGS) for j, n in enumerate(names)]
    return tuple(pd.DataFrame(t) for t in (rows, joint, lags))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=ROOT / "config/paper.yaml")
    ap.add_argument("--indices", type=Path, default=ROOT / "data/indices")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--simulations", type=int, default=5000)
    args = ap.parse_args()
    cfg = load_config(args.config, root=ROOT)
    out = args.output or cfg.output_dir / "article"
    out.mkdir(parents=True, exist_ok=True)

    names, means = monthly_means(cfg)
    indices = {"ONI": lagged(read_oni(args.indices / "oni.ascii.txt")),
               "PDO": lagged(read_pdo(args.indices / "ersst.v5.pdo.dat"))}
    region = pd.read_csv(cfg.resolve(cfg["stations_table"])).set_index("station").region.reindex(names)
    regions = list(dict.fromkeys(region))
    regional = np.column_stack([means[:, (region == r).to_numpy()].mean(axis=1) for r in regions])

    cells, joint, lags = test(names, means, indices, args.simulations)
    cells.insert(4, "region", cells.series.map(region))
    by_region, _, region_lags = test(regions, regional, indices, args.simulations)

    x = anomalies(means)
    lag = np.abs(correlation(x, indices["ONI"])).argmax(axis=0)
    rest = np.column_stack([remove(x[:, j], indices["ONI"][:, lag[j]]) for j in range(len(names))])
    _, periods, _, band = run(names, rest, args.simulations)

    for table, file in ((cells, "indices_cells"), (by_region, "indices_regions"), (joint, "indices_joint"),
                        (pd.concat([lags, region_lags]), "indices_lags"),
                        (periods, "fft_periods_without_enso")):
        table.round(4).to_csv(out / f"{file}.csv", index=False)
    print(joint.round(4).to_string(index=False), by_region.round(4).to_string(index=False), sep="\n\n")
    print("\nFFT without the ONI signal")
    print(periods[periods.period_days.isin([1623, 1328, 1043])].round(4).to_string(index=False))
    print(band.round(4).to_string(index=False))
