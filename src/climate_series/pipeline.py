"""End-to-end processing: FFT, MSTL, trend tests, Hurst/DFA and, optionally, Lyapunov.

Each configured variable is processed for every file in the data folder.
Results go to ``<output_dir>/<variable>/``.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .chaos import lyapunov
from .config import Config
from .decomposition import decompose
from .io import list_stations, load_variable, read_metadata
from .memory import long_term_memory, remove_cycle_and_trend
from .spectral import dominant_periods, spectrum
from .stations import grid_cell
from .trends import trend_tests

log = logging.getLogger(__name__)

SUMMARY_COLUMNS = ["hurst_rs_max", "hurst_rs_min", "alpha_dfa_max", "alpha_dfa_min",
                   "lyap_max", "lyap_min", "trend_variation", "trend_decade"]


def run_station(path: Path, variable: str, cfg: Config, out: Path,
                skip_lyapunov: bool = False) -> dict:
    name = path.stem
    fig_dir = out / "figures" / name
    fmt = cfg["plots"]["format"]

    meta, g = read_metadata(path), cfg["grid"]
    period = cfg.get("period") or {}
    data = load_variable(path, variable, period.get("start"), period.get("end"))
    x = data[variable].to_numpy()

    # Step 1: dominant periods (FFT)
    periods = dominant_periods(x, cfg["fft"]["n_periods"])
    log.info("%s %s: periods %s", name, variable, periods)

    # Step 2: MSTL with the leading periods and regression of the trend.
    # MSTL needs at least two cycles of each period. With the full record this
    # removes nothing; it only matters when the period is shortened.
    mstl_periods = [p for p in periods[: cfg["mstl"]["n_periods"]] if p < len(x) / 2]
    if len(mstl_periods) < len(periods[: cfg["mstl"]["n_periods"]]):
        log.warning("%s: periods longer than half the series removed from MSTL", name)
    trend = decompose(data[variable], mstl_periods, cfg["mstl"]["seasonal_deg"])

    # Significance of the trend, from the data and not from the smooth MSTL trend
    tests = trend_tests(data[variable])

    # Step 3: long-term memory (Hurst R/S and DFA), without annual cycle and trend
    h = cfg["hurst"]
    days = (data.index - data.index[0]).days.to_numpy()
    x_mem = remove_cycle_and_trend(x, days, h["harmonics"]) if h["remove_cycle_and_trend"] else x
    mem = long_term_memory(x_mem, h["min_level"], h["dfa_fit_exp"],
                           seed=cfg.get("random_seed"), rs_fit=h["rs_fit"])

    # Step 4: maximal Lyapunov exponent
    lyap = None
    lc = cfg["lyapunov"]
    if lc["enabled"] and not skip_lyapunov:
        lyap = lyapunov(x, periods[: lc["n_periods"]], lc["include_mean_period"], lc["fit"])

    if cfg["plots"]["enabled"]:
        f = lambda kind: fig_dir / f"{name}_{kind}.{fmt}"  # noqa: E731
        plots.series(data, variable, name, f("data"), fmt)
        plots.monthly(data, variable, f("monthly"), fmt)
        plots.yearly(data, variable, f("yearly"), fmt)
        plots.fft_spectrum(spectrum(x), variable, name, f("fft"), fmt)
        plots.mstl(trend, f("mstl"), fmt)
        plots.regression(trend, variable, name, f("regression"), fmt)
        plots.exponents(mem.levels, mem.hurst_rs, "Hurst R/S", "Division factor k (2^k)",
                        name, f("hurst_rs"), fmt)
        plots.exponents(mem.levels, mem.alpha_dfa, "Alpha DFA", "Division factor k (2^k)",
                        name, f("hurst_dfa"), fmt)
        if lyap and lyap.exponents:
            plots.exponents(lyap.min_tsep, lyap.exponents, "Rosenstein's Lyapunov",
                            "Period (days)", name, f("lyapunov"), fmt)

    return {
        "station": name,
        "grid_cell": grid_cell(meta.latitude, meta.longitude, g["lat_step"], g["lon_step"]),
        "variable": variable,
        "periods": " ".join(map(str, periods)),
        **{k: round(v, 4) for k, v in mem.summary.items()},
        "lyap_max": round(lyap.summary["lyap_max"], 4) if lyap else np.nan,
        "lyap_min": round(lyap.summary["lyap_min"], 4) if lyap else np.nan,
        "n_days": len(x),
        "tendency": trend.tendency,
        "trend_begin": round(trend.begin, 3),
        "trend_end": round(trend.end, 3),
        "trend_variation": round(trend.variation, 3),
        "trend_slope_per_day": trend.slope_per_day,
        "trend_r2": round(trend.rvalue ** 2, 3),
        **{k: round(v, 4) for k, v in tests.items()},
    }


def summarize(report: pd.DataFrame) -> pd.DataFrame:
    """Statistics over the distinct series: files of the same grid cell count once."""
    distinct = report.drop_duplicates("grid_cell")
    return distinct[SUMMARY_COLUMNS].agg(["max", "min", "mean", "std"]).round(4)


def run_all(cfg: Config, stations: list[str] | None = None,
            skip_lyapunov: bool = False) -> pd.DataFrame:
    """Process every variable and station. Writes ``report.csv`` and
    ``summary.csv`` for each variable."""
    paths = list_stations(cfg.data_dir)
    if stations:
        paths = [p for p in paths if p.stem in stations]
    reports = []
    for variable in cfg["variables"]:
        out = cfg.output_dir / variable
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for p in paths:
            t0 = time.time()
            rows.append(run_station(p, variable, cfg, out, skip_lyapunov))
            log.info("%s %s finished in %.0f s", p.stem, variable, time.time() - t0)
            pd.DataFrame(rows).to_csv(out / "report.csv", index=False)  # saved after each station
        report = pd.DataFrame(rows)
        summarize(report).to_csv(out / "summary.csv")
        reports.append(report)
    return pd.concat(reports, ignore_index=True)
