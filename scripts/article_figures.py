"""Summary figures of the revised article: memory, trends and station comparison.

    uv run python scripts/article_figures.py [--report FILE] [--stations DIR] [--output DIR]

Needs report.csv, written by "make run". The station figure is drawn only if
inamhi_vs_power.csv, inamhi_extended.csv and inamhi_extended_annual.csv exist
(see scripts/station_comparison/README.md).
"""
import argparse
import warnings
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from climate_series.config import load_config
from climate_series.io import load_variable
from climate_series.memory import long_term_memory, remove_cycle_and_trend

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/paper.yaml", root=ROOT)
COLORS = {"Coast": "#0072B2", "Sierra": "#D55E00", "Amazon": "#009E73", "Galapagos": "#CC79A7"}
REGIONS = {"Galapagos": "Galápagos"}
NAMES = {"ambato": "Ambato/Riobamba", "tulcan": "Tulcán", "orellana": "Francisco de Orellana",
         "el_carmen": "El Carmen"}


def name(station: str) -> str:
    return NAMES.get(station, station.replace("_", " ").title())


def memory_by_level(station: str) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    h = CONFIG["hurst"]
    data = load_variable(CONFIG.data_dir / f"{station}.csv", "T2M")
    days = (data.index - data.index[0]).days.to_numpy()
    r = long_term_memory(remove_cycle_and_trend(data.T2M.to_numpy(), days, h["harmonics"]), h["min_level"],
                         h["dfa_fit_exp"], seed=CONFIG["random_seed"], rs_fit=h["rs_fit"])
    return pd.DataFrame({"station": station, "level": r.levels, "rs": r.hurst_rs, "dfa": r.alpha_dfa})


def memory_figure(levels: pd.DataFrame, region: pd.Series, path: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.9), sharex=True)
    panels = (("rs", "(a) R/S", "Fitted exponent H"), ("dfa", "(b) DFA", "Fitted exponent α"))
    for ax, (column, title, label) in zip(axs, panels):
        for station, g in levels.groupby("station"):
            r = region[station]
            ax.plot(g.level, g[column], color=COLORS[r], lw=0.9, alpha=0.8, label=REGIONS.get(r, r))
        ax.axhline(0.5, color="0.3", lw=0.8, ls="--")
        ax.text(11, 0.51, "no memory (0.5)", ha="right", va="bottom", fontsize=7, color="0.3")
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set(xlabel="Number of levels i in Equation (3)", ylabel=label, xticks=range(3, 12), ylim=(0.45, 1.2))
    axs[1].axhline(1, color="0.6", lw=0.7, ls=":")
    handles = dict(zip(*axs[0].get_legend_handles_labels()[::-1]))
    axs[0].legend(handles.values(), handles.keys(), frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def trend_figure(report: pd.DataFrame, path: Path) -> None:
    r = report.sort_values("trend_long_decade")
    y = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(6.3, 5.2))
    for offset, kind, color, label in ((0.17, "short", "#0072B2", "AR(1), short memory"),
                                       (-0.17, "long", "#D55E00", "ARFIMA(1,d,0), long memory")):
        significant = (r[f"trend_p_{kind}"] < 0.05).to_numpy()
        slope = r[f"trend_{kind}_decade"].to_numpy()
        ax.hlines(y + offset, r[f"trend_{kind}_ci_low"], r[f"trend_{kind}_ci_high"], color=color, lw=1.1)
        ax.scatter(slope[significant], (y + offset)[significant], s=20, color=color, zorder=3, label=label)
        ax.scatter(slope[~significant], (y + offset)[~significant], s=20, facecolor="white",
                   edgecolor=color, zorder=3)
    ax.axvline(0, color="0.3", lw=0.8)
    ax.set_yticks(y, [name(s) for s in r.index])
    ax.set(xlabel="Trend 1984–2023 (°C per decade)", ylim=(-0.6, len(r) - 0.4))
    ax.scatter([], [], s=20, facecolor="white", edgecolor="0.3", label="open marker: p ≥ 0.05")
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def station_figure(table: pd.DataFrame, extended: pd.DataFrame, annual: pd.DataFrame, path: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(6.9, 6.7))
    axs = axs.ravel()
    panels = ((table, "tr", "(a) Trend 1994–2013", "°C per decade"),
              (extended, "tr21", "(b) Trend 1994–2021", "°C per decade"),
              (table, "d02", "(c) Change around 2002", "°C"))
    for ax, (data, key, title, unit) in zip(axs, panels):
        d = data.dropna(subset=[f"{key}_e"])
        x, y, s = d[f"{key}_e"], d[f"{key}_p"], d[f"{key}_dif_pv"] < 0.05
        low, high = min(x.min(), y.min()) - 0.1, max(x.max(), y.max()) + 0.1
        ax.plot([low, high], [low, high], color="0.5", lw=0.8, ls="--")
        ax.text(high - 0.12 * (high - low), high - 0.06 * (high - low), "1:1", ha="right", fontsize=7, color="0.4")
        ax.axhline(0, color="0.85", lw=0.7, zorder=0)
        ax.axvline(0, color="0.85", lw=0.7, zorder=0)
        ax.scatter(x[s], y[s], s=18, color="#D55E00", alpha=0.85, lw=0, label="difference p < 0.05")
        ax.scatter(x[~s], y[~s], s=18, facecolor="white", edgecolor="#0072B2", label="difference p ≥ 0.05")
        ax.plot(x.median(), y.median(), marker="+", ms=13, mew=2, color="k", ls="", label="median")
        ax.set_title(f"{title}, {len(d)} stations", loc="left", fontsize=8.5)
        ax.set(xlabel=f"INAMHI station ({unit})", ylabel=f"POWER cell ({unit})",
               xlim=(low, high), ylim=(low, high), aspect="equal")
    axs[0].legend(frameon=False, fontsize=7, loc="lower right")
    ax = axs[3]
    ax.axhline(0, color="0.85", lw=0.7, zorder=0)
    ax.plot(annual.index, annual.power, color="#D55E00", lw=1.6, marker="s", ms=3.5, label="POWER")
    ax.plot(annual.index, annual.station, color="#0072B2", lw=1.6, marker="o", ms=3.5, label="INAMHI stations")
    ax.set_title(f"(d) Annual mean, {len(extended)} stations", loc="left", fontsize=8.5)
    ax.set(xlabel="Year", ylabel="Anomaly (°C)", ylim=(-1.05, 0.95), box_aspect=1)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", type=Path, default=CONFIG.output_dir / "T2M/report.csv")
    ap.add_argument("--stations", type=Path, default=ROOT / "data/station_comparison",
                    help="folder with the outputs of the station comparison")
    ap.add_argument("--output", type=Path, default=CONFIG.output_dir / "article")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.7})
    report = pd.read_csv(args.report).drop_duplicates("grid_cell").set_index("station")
    trend_figure(report, args.output / "trends.png")
    tables = [args.stations / f for f in ("inamhi_vs_power.csv", "inamhi_extended.csv", "inamhi_extended_annual.csv")]
    if all(t.exists() for t in tables):
        station_figure(pd.read_csv(tables[0]), pd.read_csv(tables[1]), pd.read_csv(tables[2], index_col="year"),
                       args.output / "stations.png")
    with Pool() as pool:
        levels = pd.concat(pool.map(memory_by_level, report.index, chunksize=1))
    levels.to_csv(args.output / "memory_by_level.csv", index=False)
    region = pd.read_csv(CONFIG.resolve(CONFIG["stations_table"])).set_index("station").region
    memory_figure(levels, region, args.output / "memory.png")
