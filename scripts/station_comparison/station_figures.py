"""Figures of the station data and of the methods applied to the long station series.

    uv run --group stations python scripts/station_comparison/station_figures.py data_dir [--output DIR]

Needs the prepared daily data of INAMHI and, in ``data_dir``, the outputs of
compare_inamhi.py, compare_inamhi_daily.py and station_methods.py. Writes to
results/paper/article/ by default:

  station_map.png           stations and grid cells
  station_availability.png  months with data
  station_cycle.png         mean annual cycle, station and POWER
  station_memory.png        DFA exponents with and without the ENSO signal
  station_mstl.png          trend components of MSTL
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import YEARBOOKS
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from article_figures import name  # noqa: E402
from compare_inamhi_daily import MONTHS, YEARBOOK_CODES, load_daily, monthly_means  # noqa: E402
from station_methods import load, mstl_parts, whole_years  # noqa: E402

from climate_series.stations import grid_cell  # noqa: E402

STATION, POWER = "#0072B2", "#D55E00"
SHORT_NAMES = {"M0001": "Inguincho", "M0102": "El Ángel", "M0103": "San Gabriel", "M0024": "Iñaquito", "M0004": "Rumipamba",
               "M0258": "Querochaca", "M0008": "Puyo", "M0026": "Puerto Ila", "M1095": "La Troncal"}
HALO = [pe.withStroke(linewidth=1.8, foreground="white")]
# label offsets in the map, in points
OFFSETS = {"M0001": (4, 2), "M0102": (-4, -1), "M0128": (-4, 3), "M0258": (-4, -5), "M0141": (-4, -1), "M1095": (4, -3),
           "M0139": (4, -4), "M0138": (4, 1), "M0024": (-4, 1), "M0041": (-4, -2), "M0008": (-4, 0), "M1219": (-4, 3),
           "M0070": (-4, -4), "M1096": (-4, -1), "M0004": (-4, 0), "M0171": (-4, -1), "M0189": (-4, 0), "M0292": (-4, 0),
           "M0026": (-4, 0), "M0192": (-4, 0), "M0107": (4, -1), "M0224": (4, 2)}
NAME_BELOW = {"ambato", "cuenca", "machala", "orellana", "zamora"}


def title(code: str, cell: str) -> str:
    return f"{SHORT_NAMES.get(code, code)} ({name(cell)})"


def standard(code: str) -> str:
    """Code of the daily file for a code of the yearbooks."""
    return {"MA2V": "M1096", **YEARBOOK_CODES}.get(code, "M0" + code[1:] if len(code) == 4 else code)


def map_table(folder: Path) -> pd.DataFrame:
    """Stations of the map: kind 2 (1994-2013 and 1994-2021), 1 (1994-2013) and 0 (at least 60 months, cells of the article)."""
    monthly = pd.read_csv(YEARBOOKS / "inamhi_monthly.csv").query("year <= 2013").dropna(subset=["tmean"])
    sites = pd.read_csv(YEARBOOKS / "inamhi_coordinates.csv")
    sites = sites.assign(code=sites.code.map(standard)).drop_duplicates("code").set_index("code")
    trend = pd.read_csv(folder / "inamhi_vs_power.csv").dropna(subset=["tr_e"])
    long = set(pd.read_csv(folder / "inamhi_extended.csv").code)
    months = monthly.assign(code=monthly.code.map(standard)).drop_duplicates(["code", "year", "month"]).groupby("code").size()
    daily, _ = load_daily()
    recent = monthly_means(daily)["2014":"2021"].notna().sum()
    months = months.add(recent, fill_value=0)
    kind = {c: 0 for c in months.index[months >= 60]} | {standard(c): 1 for c in trend.code}
    kind = {c: 2 if c in long else k for c, k in kind.items() if c in sites.index}
    t = sites.loc[list(kind), ["latitude", "longitude"]].assign(kind=pd.Series(kind))
    t["cell"] = [grid_cell(a, o, 0.5, 0.625) for a, o in zip(t.latitude, t.longitude)]
    return t


def draw_map(ax, extent, table, cells, land, labels=True):
    ax.set_facecolor("#e4eef5")
    for feature in land:
        for polygon in feature["geometry"]["coordinates"]:
            ring = np.array(polygon[0])
            ax.fill(ring[:, 0], ring[:, 1], facecolor="#f7f7f5", edgecolor="none", zorder=0)
            ax.plot(ring[:, 0], ring[:, 1], color="#555555", lw=0.6, zorder=2.5)
    x0, x1, y0, y1 = extent
    best = table.groupby("cell").kind.max()
    for cell, station in cells.items():
        i, j = map(int, cell.split("_"))
        y, x = i * 0.5 - 90, j * 0.625 - 180
        if not (x0 < x < x1 and y0 < y < y1):
            continue
        k = best.get(cell, 0)
        ax.add_patch(Rectangle((x - 0.3125, y - 0.25), 0.625, 0.5, facecolor={2: "#86b6ef", 1: "#cde2fb"}.get(k, "white"),
                               edgecolor="#b9b9b4", hatch=None if k else "////", lw=0, zorder=2, alpha=0.9))
        ax.add_patch(Rectangle((x - 0.3125, y - 0.25), 0.625, 0.5, facecolor="none", edgecolor="#333333", lw=0.8, zorder=3))
        below = station in NAME_BELOW
        text = {"ambato": "Ambato/\nRiobamba", "orellana": "F. de Orellana"}.get(station, name(station))
        ax.annotate(text, (x - 0.3125, y - 0.25 if below else y + 0.25), xytext=(2, 2 if below else -2),
                    textcoords="offset points", va="bottom" if below else "top", fontsize=5.4 if len(text) > 13 else 6,
                    fontweight="bold", color="#111111", zorder=7, path_effects=HALO)
    styles = {2: dict(marker="o", ms=5, mfc="#184f95", mec="white", mew=0.7), 1: dict(marker="o", ms=4.6, mfc="white", mec="#184f95", mew=1.2),
              0: dict(marker="^", ms=4.2, mfc="white", mec="#555555", mew=0.8)}
    for s in table[table.longitude.between(x0, x1) & table.latitude.between(y0, y1)].itertuples():
        if s.cell not in cells:
            if s.kind:
                ax.plot(s.longitude, s.latitude, "o", ms=3.2, mfc="#8a8a86", mec="white", mew=0.4, zorder=4)
            continue
        if s.kind == 0 and best[s.cell] > 0:
            continue
        ax.plot(s.longitude, s.latitude, ls="", zorder=5 + (s.kind > 0) + 0.5 * (s.kind == 1), **styles[s.kind])
        dx, dy = OFFSETS.get(s.Index, (4, 0))
        ax.annotate(s.Index, (s.longitude, s.latitude), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right", va="center", fontsize=5.3, color="#111111", zorder=8, path_effects=HALO)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    for axis, sides in ((ax.xaxis, "WE"), (ax.yaxis, "SN")):
        axis.set_major_locator(plt.MultipleLocator(1))
        axis.set_major_formatter(lambda v, _, h=sides: "0°" if abs(v) < 1e-9 else f"{abs(v):.0f}°{h[int(v > 0)]}")
    ax.tick_params(labelsize=6.5, length=2.5)


def map_figure(table: pd.DataFrame, path: Path) -> None:
    cells = pd.read_csv(ROOT / "data/stations.csv").drop_duplicates("grid_cell").set_index("grid_cell").station.to_dict()
    land = json.loads((ROOT / "data/map/countries.geojson").read_text(encoding="utf-8"))["features"]
    fig = plt.figure(figsize=(7.1, 7.35))
    ax = fig.add_axes([0.055, 0.035, 0.94, 0.955])
    draw_map(ax, (-81.25, -75.1, -4.6, 1.95), table, cells, land)
    inset = ax.inset_axes([-81.19, 0.87, 1.72, 1.02], transform=ax.transData)
    draw_map(inset, (-91.05, -89.33, -1.22, -0.20), table, cells, land)
    inset.tick_params(labelbottom=False, labelleft=False, length=0)
    inset.text(0.98, 0.96, "Galápagos", transform=inset.transAxes, ha="right", va="top", fontsize=6, style="italic")
    for a in (ax, inset):
        a.spines[:].set_visible(True)

    def point(**k):
        return Line2D([], [], ls="", **k)
    handles = [Patch(fc="#86b6ef", ec="#333333", lw=0.8), Patch(fc="#cde2fb", ec="#333333", lw=0.8),
               Patch(fc="white", ec="#b9b9b4", hatch="////", lw=0.8), point(marker="o", ms=5, mfc="#184f95", mec="white"),
               point(marker="o", ms=4.6, mfc="white", mec="#184f95", mew=1.2),
               point(marker="^", ms=4.2, mfc="white", mec="#555555", mew=0.8), point(marker="o", ms=3.2, mfc="#8a8a86", mec="white", mew=0.4)]
    ax.legend(handles, ["Cell with a station used in 1994–2021", "Cell with stations used only in 1994–2013",
                        "Cell without a station used in the trends", "Station used in 1994–2013 and 1994–2021",
                        "Station used only in 1994–2013", "Short record (≥ 60 months), in cells without the above",
                        "Station used in the trends, outside the study cells"],
              loc="lower right", fontsize=6.2, framealpha=1, edgecolor="#999999", borderpad=0.7, labelspacing=0.55)
    fig.savefig(path, dpi=300)


def availability_figure(monthly: pd.DataFrame, sites: pd.DataFrame, path: Path) -> None:
    daily, _ = load_daily()
    y = pd.read_csv(YEARBOOKS / "inamhi_monthly.csv").query("year <= 2013").dropna(subset=["tmean"])
    yearbooks = y.groupby([y.year, y.month]).size()
    yearbooks.index = pd.to_datetime([f"{a}-{m:02d}-01" for a, m in yearbooks.index])
    count = monthly_means(daily).notna().sum(axis=1)[:"2021"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.9, 4.3), sharex=True, height_ratios=(1, 1.5))
    a.step(yearbooks.index, yearbooks, where="post", color="#009E73", lw=1.3)
    a.step(count.index, count, where="post", color=STATION, lw=1.3)
    a.text(pd.Timestamp("2007-06-01"), 97, "yearbooks", color="0.2", fontsize=7.5, ha="right")
    a.text(pd.Timestamp("2015-01-01"), 37, "daily data", color="0.2", fontsize=7.5)
    a.set(ylabel="Stations", ylim=(0, None))
    a.set_title("(a) Stations with a monthly mean", loc="left", fontsize=8.5)
    for i, code in enumerate(monthly.columns[::-1]):
        ok = monthly[code].notna()
        for months, color in ((MONTHS[MONTHS < "2000"], "#009E73"), (MONTHS[MONTHS >= "2000"], STATION)):
            present = months[ok[months].to_numpy()]
            b.broken_barh([(m, pd.offsets.MonthEnd(1) + m - m + pd.Timedelta(days=1)) for m in present], (i - 0.33, 0.66), color=color, lw=0)
    b.set_yticks(range(len(monthly.columns)), [title(c, sites.cell[c]) for c in monthly.columns[::-1]])
    b.set_title("(b) Nine long series in the cells of this study", loc="left", fontsize=8.5)
    b.tick_params(axis="y", length=0)
    b.set(xlabel="Year", xlim=(pd.Timestamp("1994-01-01"), pd.Timestamp("2022-01-01")))
    b.legend([Patch(color="#009E73"), Patch(color=STATION)], ["yearbooks", "daily data"], frameon=False, fontsize=7, ncol=2,
             loc="lower right", bbox_to_anchor=(1, 0.98))
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def small_multiples(sites):
    fig, axs = plt.subplots(3, 3, figsize=(6.9, 5.6), sharex=True, sharey=True)
    for i, (ax, code) in enumerate(zip(axs.ravel(), sites.index)):
        ax.set_title(f"({'abcdefghi'[i]}) {title(code, sites.cell[code])}", loc="left", fontsize=7.8)
        ax.axhline(0, color="0.85", lw=0.7, zorder=0)
    return fig, axs


def finish(fig, axs, path, ylabel, station="Station", power="POWER"):
    axs[0, 0].legend([Line2D([], [], color=STATION, lw=1.6), Line2D([], [], color=POWER, lw=1.6)], [station, power],
                     frameon=False, fontsize=7, loc="best")
    fig.supylabel(ylabel, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def cycle_figure(monthly, power, sites, path):
    fig, axs = small_multiples(sites)
    for ax, code in zip(axs.ravel(), sites.index):
        ok = monthly[code].notna()
        for s, color, marker in ((monthly[code][ok], STATION, "o"), (power[code][ok], POWER, "s")):
            c = s.groupby(s.index.month).mean()
            ax.plot(c.index, c - c.mean(), color=color, marker=marker, ms=3, lw=1.5)
        ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    finish(fig, axs, path, "Monthly mean minus annual mean (°C)")


def mstl_figure(monthly, power, sites, path):
    fig, axs = small_multiples(sites)
    for ax, code in zip(axs.ravel(), sites.index):
        s = whole_years(monthly[code])
        for x, color in ((s, STATION), (power[code].where(monthly[code].notna())[s.index], POWER)):
            t = mstl_parts(x, False).trend
            ax.plot(t.index, t - t.mean(), color=color, lw=1.4)
        ax.set_xticks(pd.to_datetime(["1995", "2005", "2015"]), ["1995", "2005", "2015"])
    finish(fig, axs, path, "Trend component minus its mean (°C)")


def memory_figure(table: pd.DataFrame, sites, path):
    t = table[(table.model == "AR(p)") & (table.source != "power_full")]
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 3.6), sharey=True, sharex=True)
    y = np.arange(len(sites))[::-1]
    for ax, source, label, color in ((axs[0], "station", "(a) INAMHI stations", STATION), (axs[1], "power", "(b) POWER, same gaps", POWER)):
        g = t[(t.source == source) & (t.method == "DFA") & (t.level == 3)]
        full, without = (g[g.removed == r].set_index("code").loc[sites.index] for r in ("none", "ONI"))
        ax.barh(y, full.null_high - 0.4, left=0.4, height=0.62, color="0.92", zorder=0)
        ax.hlines(y, without.exponent, full.exponent, color=color, lw=1, alpha=0.5)
        ax.scatter(full.exponent, y, s=26, color=color, zorder=3)
        ax.scatter(without.exponent, y, s=26, facecolor="white", edgecolor=color, zorder=3)
        ax.axvline(0.5, color="0.3", lw=0.8, ls="--")
        ax.set_title(label, loc="left", fontsize=8.5)
        ax.set(xlabel="DFA exponent α, largest scales (i = 3)", xlim=(0.4, 1.12))
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(y, [title(c, sites.cell[c]) for c in sites.index])
    fig.legend([Line2D([], [], ls="", marker="o", ms=5, color="0.3"), Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="0.3"),
                Patch(color="0.88")], ["series", "without the ONI signal", "expected from short memory (up to the 97.5% quantile)"],
               frameon=False, fontsize=7, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--output", type=Path, default=ROOT / "results/paper/article")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                         "hatch.linewidth": 0.5})
    monthly, _, power, _, sites = load()
    order = [c for c in SHORT_NAMES if c in sites.index] + [c for c in sites.index if c not in SHORT_NAMES]
    monthly, power, sites = monthly[order], power[order], sites.loc[order]
    map_figure(map_table(args.data_dir), args.output / "station_map.png")
    availability_figure(monthly, sites, args.output / "station_availability.png")
    cycle_figure(monthly, power, sites, args.output / "station_cycle.png")
    memory_figure(pd.read_csv(args.data_dir / "methods_memory.csv"), sites, args.output / "station_memory.png")
    mstl_figure(monthly, power, sites, args.output / "station_mstl.png")
