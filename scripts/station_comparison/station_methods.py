"""FFT, Hurst R/S, DFA, MSTL and trend tests of the article on the long INAMHI series.

    uv run --group stations python scripts/station_comparison/station_methods.py data_dir
        [--simulations N] [--only spectrum trend enso memory mstl]

Applies the methods of the article to the stations of its cells with at least
70% of the months of 1994-2021. The series are those of compare_inamhi_daily.py:
yearbooks for 1994-1999 and daily data from 2000 onwards.

Every estimate is made for the station (source "station") and for the POWER
cell that contains it with the same gaps ("power"), so that differences
between them do not come from the sampling. POWER without gaps ("power_full")
shows the effect of the gaps.

spectrum  Monthly anomalies, from the first to the last calendar year with at
          least 9 months. Gaps are interpolated. The noise, AR(1) or
          ARFIMA(1, d, 0), is simulated with the same gaps and goes through the
          same steps, so the p-values take the interpolation into account.
trend     GLS with AR(1) and ARFIMA(1, d, 0) noise. The likelihood uses only
          the observed months, without interpolation. Also with the ONI as a
          second predictor, and for station minus POWER.
enso      Slope of the monthly anomalies on the ONI at the lag of the region,
          with phase-randomized surrogates of the ONI.
memory    Daily data of 2000-2021 without annual cycle and trend. Missing days
          are removed, as in the article. The exponents are compared with those
          of AR(1) and AR(p) noise, simulated with the same gaps. Repeated
          after removing the ONI at the lag of the region (removed = "ONI").
mstl      Monthly means with periods of 6 and 12 months, and daily data with
          182 and 365 days for stations with at least 94% of the days. Gaps
          are filled with the climatology plus interpolated anomalies, from the first
          to the last observation.

Outputs, in ``data_dir``: methods_<part>.csv. They derive from data that INAMHI
provides on request and are not in this repository.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from common import YEARBOOKS, power_daily
from scipy.linalg import toeplitz
from scipy.signal import lfilter

from climate_series.decomposition import decompose
from climate_series.memory import remove_cycle_and_trend, subseries_sizes
from climate_series.stations import grid_cell
from climate_series.trends import ar1_trend, arfima_acf, arfima_trend

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from climate_indices import read_oni  # noqa: E402
from compare_inamhi_daily import MONTHS, join, load_daily, monthly_means, yearbook_means  # noqa: E402
from enso_inamhi import LAGS, REGION_LAG, region, responses, surrogates  # noqa: E402
from fft_red_noise import MODELS, Noise, p_value, periodogram  # noqa: E402
from hurst_short_memory import BURN_IN, exponents  # noqa: E402

DAYS = pd.date_range("2000-01-01", "2021-12-31")
MIN_COVERAGE = 0.7
MAX_ORDER = 30
SEED = 42


# ---------------------------------------------------------------- spectrum

def whole_years(series: pd.Series, min_months: int = 9) -> pd.Series:
    """From the first to the last calendar year with at least ``min_months`` values."""
    count = series.notna().groupby(series.index.year).sum()
    years = count.index[count >= min_months]
    return series[str(years[0]):str(years[-1])]


def gap_anomalies(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Anomalies (time, series) without monthly climatology and trend, both fitted to the months in ``ok``.

    The other months are interpolated, or zero at the ends.
    """
    n = len(x)
    t = np.arange(n)
    design = np.column_stack([np.eye(12)[t % 12], (t - n / 2) / n])
    a = x - design @ np.linalg.lstsq(design[ok], x[ok], rcond=None)[0]
    a[~ok] = 0
    inside = np.where(~ok & (t > t[ok][0]) & (t < t[ok][-1]))[0]
    if len(inside):
        known = t[ok]
        right = np.searchsorted(known, inside)
        a0, a1 = known[right - 1], known[right]
        w = ((inside - a0) / (a1 - a0))[:, None]
        a[inside] = a[a0] * (1 - w) + a[a1] * w
    return a


def spectrum_rows(series: pd.Series, labels: dict, simulations: int) -> list[dict]:
    s = whole_years(series)
    x, ok = s.to_numpy(float)[:, None], s.notna().to_numpy()
    n = len(x)
    a = gap_anomalies(np.where(ok[:, None], x, 0), ok)
    p = periodogram(a)
    k = np.arange(1, n // 2)
    years = n / 12 / k
    long, band = (k > 1) & (k < n // 12), (years >= 2) & (years <= 7)
    # seasonal cycle: harmonics of the available months, with the trend
    t = np.arange(n)
    w = 2 * np.pi * (t + 0.5) / 12
    design = np.column_stack([np.ones(n), t / n] + [f(h * w) for h in (1, 2) for f in (np.cos, np.sin)])
    c = np.linalg.lstsq(design[ok], x[ok, 0], rcond=None)[0]
    full = periodogram((a[:, 0] + design[:, 2:] @ c[2:])[:, None])[:, 0]
    rows = []
    for model, d_values in MODELS.items():
        noise = Noise(n, d_values)
        ratio, best = noise.fit(p)
        phi, d = noise.parameters[best[0]]
        chol = np.linalg.cholesky(toeplitz(arfima_acf(n, phi, d)))
        e = chol @ np.random.default_rng(SEED).normal(size=(n, simulations))
        sims = noise.fit(periodogram(gap_anomalies(e, ok)))[0].T
        ratio = ratio[:, 0]
        top = np.where(long)[0][ratio[long].argmax()]
        near = {h: (p[:, 0] / ratio)[[h * n // 12 - 2, h * n // 12]].mean() for h in (1, 2)}
        rows.append({**labels, "model": model, "first": s.index[0].year, "last": s.index[-1].year,
                     "missing": (~ok).mean(), "phi": phi, "d": d,
                     "annual_amplitude": np.hypot(*c[2:4]), "annual_peak_month": np.arctan2(c[3], c[2]) / (2 * np.pi) * 12 % 12 + 0.5,
                     "p_annual": np.exp(-full[n // 12 - 1] / near[1]),
                     "semiannual_amplitude": np.hypot(*c[4:6]), "p_semiannual": np.exp(-full[n // 6 - 1] / near[2]),
                     "ratio_2_7_years": ratio[band].mean(),
                     "p_2_7_years": p_value(sims[:, band].mean(axis=1), ratio[band].mean()),
                     "top_period_years": years[top], "p_top_local": p_value(sims[:, top], ratio[top]),
                     "p_top_any": p_value(sims[:, long].max(axis=1), ratio[top])})
    return rows


# ------------------------------------------------------------------- trend

def trend_rows(series: pd.Series, oni: pd.Series, labels: dict) -> list[dict]:
    rows = []
    for first, last in ((1994, 2013), (1994, 2021)):
        s = series[str(first):str(last)]
        at = np.where(s.notna())[0]
        s = s.iloc[at]
        y = (s - s.groupby(s.index.month).transform("mean")).to_numpy()
        decades = (s.index.year + (s.index.month - 0.5) / 12).to_numpy() / 10
        index = oni.reindex(s.index).to_numpy()
        for predictor, extra in (("none", ()), ("ONI", (index - index.mean(),))):
            for model, f in (("AR(1)", ar1_trend), ("ARFIMA(1,d,0)", arfima_trend)):
                r = f(y, decades, extra, at)
                rows.append({**labels, "period": f"{first}-{last}", "months": len(y), "predictor": predictor,
                             "model": model, "slope": r["slope"], "ci_low": r["slope"] - 1.96 * r["se"],
                             "ci_high": r["slope"] + 1.96 * r["se"], "p": r["p"], "phi": r["params"][0],
                             "d": r["params"][1] if len(r["params"]) > 1 else 0.0})
    return rows


# -------------------------------------------------------------------- ENSO

def enso_rows(series: pd.Series, index: np.ndarray, lag: int, labels: dict) -> list[dict]:
    r, slope = responses(series.to_numpy(float), index)
    best = np.abs(r[:, 0]).argmax()
    return [{**labels, "lag": lag, "slope": slope[lag, 0], "r": r[lag, 0],
             "p": p_value(np.abs(slope[lag, 1:]), abs(slope[lag, 0])), "best_lag": LAGS[best], "best_r": r[best, 0],
             "p_best": p_value(np.abs(r[:, 1:]).max(axis=0), abs(r[best, 0]))}]


# ------------------------------------------------------------------ memory

def fit_ar_gaps(x: np.ndarray, max_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares AR coefficients and residuals from the days whose ``max_order`` previous days exist. Order by BIC."""
    table = np.column_stack([x[max_order - k:len(x) - k] for k in range(max_order + 1)])
    table = table[np.isfinite(table).all(axis=1)]
    y, lags = table[:, 0], table[:, 1:]
    best = None
    for p in range(1, max_order + 1):
        c = np.linalg.lstsq(lags[:, :p], y, rcond=None)[0]
        e = y - lags[:, :p] @ c
        bic = len(y) * np.log(e @ e / len(y)) + p * np.log(len(y))
        if best is None or bic < best[0]:
            best = bic, c, e
    return best[1], best[2] - best[2].mean()


def daily_index(oni: pd.Series, lag: int) -> pd.Series:
    """Monthly index, ``lag`` months earlier, interpolated between the middles of the months."""
    middle = oni.shift(lag).set_axis(oni.index + pd.Timedelta(days=14))
    return middle.reindex(DAYS.union(middle.index)).interpolate("time").reindex(DAYS)


def simulate_memory(args) -> np.ndarray:
    seed, c, e, days = args
    draw = np.random.default_rng([SEED, seed]).choice(e, days[-1] + 1 + BURN_IN)
    return exponents(lfilter([1], np.r_[1, -c], draw)[BURN_IN:][days], days)


def memory_rows(series: pd.Series, labels: dict, simulations: int, pool, index: pd.Series | None = None) -> list[dict]:
    """``index`` is a daily series whose linear effect is removed before the analysis."""
    s = series.dropna()
    days = (s.index - s.index[0]).days.to_numpy()
    x = remove_cycle_and_trend(s.to_numpy(float), days)
    if index is not None:
        z = remove_cycle_and_trend(index[s.index].to_numpy(), days)
        x = x - z * (z @ x) / (z @ z)
    levels = subseries_sizes(len(x))[0]
    observed = exponents(x, days)
    regular = np.full(days[-1] + 1, np.nan)
    regular[days] = x
    rows = []
    for model, order in (("AR(1)", 1), ("AR(p)", MAX_ORDER)):
        c, e = fit_ar_gaps(regular, order)
        null = np.array(list(pool.map(simulate_memory, [(k, c, e, days) for k in range(simulations)], chunksize=10)))
        for q, method in enumerate(("R/S", "DFA")):
            for j, level in enumerate(levels):
                low, median, high = np.quantile(null[:, q, j], (0.025, 0.5, 0.975))
                rows.append({**labels, "removed": "none" if index is None else "ONI", "days": len(x), "model": model, "order": len(c), "method": method,
                             "level": level, "exponent": observed[q, j], "null_median": median, "null_low": low,
                             "null_high": high, "p": p_value(null[:, q, j], observed[q, j])})
    return rows


# -------------------------------------------------------------------- MSTL

def fill(series: pd.Series, harmonics: int, year: float) -> pd.Series:
    """Gaps filled with the annual cycle and trend plus the interpolated anomalies."""
    t = np.arange(len(series), dtype=float)
    ok = series.notna().to_numpy()
    w = 2 * np.pi * t / year
    design = np.column_stack([np.ones(len(t)), t / len(t)]
                             + [f(k * w) for k in range(1, harmonics + 1) for f in (np.sin, np.cos)])
    base = design @ np.linalg.lstsq(design[ok], series.to_numpy(float)[ok], rcond=None)[0]
    rest = series.to_numpy(float) - base
    return pd.Series(np.where(ok, series, base + np.interp(t, t[ok], rest[ok])), series.index)


def mstl_parts(series: pd.Series, daily: bool) -> pd.DataFrame:
    """Components and the straight line fitted to the trend component."""
    r = decompose(fill(series, 3 if daily else 5, 365.2425 if daily else 12), [182, 365] if daily else [6, 12])
    c = r.decomposition
    line = np.linspace(r.begin, r.end, len(series))
    return pd.DataFrame({"trend": c.trend, "seasonal": c.seasonal.sum(axis=1), "resid": c.resid, "line": line})


def mstl_rows(sources: dict[str, pd.Series], labels: dict, daily: bool) -> list[dict]:
    parts = {k: mstl_parts(s, daily) for k, s in sources.items()}
    decades = len(parts["station"]) / (3652.425 if daily else 120)
    around = {k: p.trend - p.line for k, p in parts.items()}
    rows = []
    for k, p in parts.items():
        rows.append({**labels, "source": k, "step": "daily" if daily else "monthly", "decades": decades,
                     "missing": sources[k].isna().mean(), "line_per_decade": (p.line.iloc[-1] - p.line.iloc[0]) / decades,
                     "sd_seasonal": p.seasonal.std(), "sd_trend_around_line": around[k].std(), "sd_resid": p.resid.std(),
                     "r_trend_with_station": np.corrcoef(around[k], around["station"])[0, 1],
                     "r_seasonal_with_station": np.corrcoef(p.seasonal, parts["station"].seasonal)[0, 1]})
    return rows


# -------------------------------------------------------------------- main

def load():
    """Monthly and daily series of the chosen stations and of their POWER cells, and the table of stations."""
    daily, stations = load_daily()
    monthly = join(monthly_means(daily), yearbook_means(pd.read_csv(YEARBOOKS / "inamhi_monthly.csv")))
    cells = pd.read_csv(ROOT / "data/stations.csv").drop_duplicates("grid_cell").set_index("grid_cell").station
    stations["cell"] = [cells.get(grid_cell(a, o, 0.5, 0.625)) for a, o in zip(stations.latitude, stations.longitude)]
    chosen = [c for c in monthly if isinstance(stations.cell[c], str) and monthly[c].notna().mean() >= MIN_COVERAGE]
    wide = daily.pivot(index="date", columns="code", values="tmean").reindex(DAYS)[chosen]
    box = power_daily(slice(-5.5, 2), slice(-92, -74))
    power = pd.DataFrame({c: box.sel(lat=stations.latitude[c], lon=stations.longitude[c], method="nearest").to_series()
                          for c in chosen})
    sites = stations.loc[chosen].copy()
    sites["region"] = [region(o, z) for o, z in zip(sites.longitude, sites.elevation)]
    return monthly[chosen], wide, power.resample("MS").mean().reindex(MONTHS), power.reindex(DAYS), sites


def main() -> None:
    parts = ("spectrum", "trend", "enso", "memory", "mstl")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--simulations", type=int, default=1000)
    ap.add_argument("--only", nargs="+", choices=parts, default=parts)
    args = ap.parse_args()
    monthly, daily, power_month, power_day, sites = load()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    oni = read_oni(ROOT / "data/indices/oni.ascii.txt")
    index = surrogates(oni, 5000, months=MONTHS.to_period("M"))
    oni.index = oni.index.to_timestamp()
    rows = {p: [] for p in args.only}
    with ProcessPoolExecutor() as pool:
        futures = []
        for c, site in sites.iterrows():
            lag = REGION_LAG[site.region]
            month = {"station": monthly[c], "power": power_month[c].where(monthly[c].notna()), "power_full": power_month[c]}
            day = {"station": daily[c], "power": power_day[c].where(daily[c].notna()), "power_full": power_day[c]}
            names = {"cell": site.cell, "code": c, "station_name": site.station, "region": site.region}
            for k in month:
                labels = {**names, "source": k}
                if "spectrum" in rows:
                    futures.append(("spectrum", pool.submit(spectrum_rows, month[k], labels, 5 * args.simulations)))
                if "enso" in rows:
                    rows["enso"] += enso_rows(month[k], index, lag, labels)
            if "trend" in rows:
                for k, s in {**month, "difference": month["station"] - month["power"]}.items():
                    futures.append(("trend", pool.submit(trend_rows, s, oni.shift(lag), {**names, "source": k})))
            if "mstl" in rows:
                span = whole_years(month["station"]).index
                futures.append(("mstl", pool.submit(mstl_rows, {k: s[span] for k, s in month.items()}, names, False)))
                if daily[c].notna().mean() >= 0.94:
                    futures.append(("mstl", pool.submit(mstl_rows, {k: s[daily[c].first_valid_index():daily[c].last_valid_index()]
                                                                    for k, s in day.items()}, names, True)))
            if "memory" in rows:
                for k in day:
                    for removed in (None,) if k == "power_full" else (None, daily_index(oni, lag)):
                        rows["memory"] += memory_rows(day[k], {**names, "source": k}, args.simulations, pool, removed)
        for part, f in futures:
            rows[part] += f.result()
    for part, r in rows.items():
        pd.DataFrame(r).round(4).to_csv(args.data_dir / f"methods_{part}.csv", index=False)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
