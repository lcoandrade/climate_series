"""Map of the locations and of the reanalysis grid cells that represent them."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

GAP_DEG = 4.0       # a longitude gap larger than this starts a new panel
MARGIN_DEG = 0.5


def cell_center(cell: str, lat_step: float, lon_step: float) -> tuple[float, float]:
    """Latitude and longitude of the center of a cell written by ``grid_cell``."""
    i, j = map(int, cell.split("_"))
    return i * lat_step - 90, j * lon_step - 180


def label_text(name: str) -> str:
    return name.replace("_", " ").title()


def _panels(lon: pd.Series) -> list[np.ndarray]:
    """Groups of stations separated by wide longitude gaps, from west to east."""
    order = np.argsort(lon.to_numpy())
    breaks = np.where(np.diff(lon.to_numpy()[order]) > GAP_DEG)[0] + 1
    return np.split(order, breaks)


def station_map(table: str | Path, outlines: str | Path, lat_step: float, lon_step: float,
                path: Path) -> None:
    """One panel per group of distant locations, all at the same scale.

    Cells are colored by their mean elevation. Cells with more than one
    location, whose series are identical, have a thick outline.
    """
    st = pd.read_csv(table)
    centers = [cell_center(c, lat_step, lon_step) for c in st.grid_cell]
    st["clat"], st["clon"] = zip(*centers)
    countries = json.loads(Path(outlines).read_text(encoding="utf-8"))["features"]

    extents = []
    for idx in _panels(st.longitude):
        g = st.iloc[idx]
        extents.append((g.clon.min() - lon_step / 2 - MARGIN_DEG, g.clon.max() + lon_step / 2 + MARGIN_DEG,
                        g.clat.min() - lat_step / 2 - MARGIN_DEG, g.clat.max() + lat_step / 2 + MARGIN_DEG))
    widths = [e[1] - e[0] for e in extents]
    height = max(e[3] - e[2] for e in extents)
    scale = 7.5 / height                                     # inches per degree
    fig, axs = plt.subplots(1, len(extents), squeeze=False, layout="constrained",
                            figsize=(scale * sum(widths) + 2.2, 8.2),
                            gridspec_kw={"width_ratios": widths})
    cmap, norm = plt.get_cmap("YlOrBr"), plt.Normalize(0, st.cell_elevation_m.max())
    for ax, (x0, x1, y0, y1) in zip(axs[0], extents):
        ax.set_facecolor("#e4eef5")
        for f in countries:
            for polygon in f["geometry"]["coordinates"]:
                ring = np.array(polygon[0])
                ax.fill(ring[:, 0], ring[:, 1], facecolor="#f7f7f5", edgecolor="#555555", linewidth=0.8)
        inside = st[st.longitude.between(x0, x1)]
        for cell, g in inside.groupby("grid_cell"):
            shared = len(g) > 1
            ax.add_patch(Rectangle((g.clon.iloc[0] - lon_step / 2, g.clat.iloc[0] - lat_step / 2),
                                   lon_step, lat_step, alpha=0.85, zorder=3 + shared,
                                   facecolor=cmap(norm(g.cell_elevation_m.iloc[0])),
                                   edgecolor="#1f4e9c" if shared else "#444444",
                                   linewidth=2.4 if shared else 0.7))
        ax.plot(inside.longitude, inside.latitude, "o", color="black", markeredgecolor="white",
                markersize=5.5, zorder=5)
        for s in inside.itertuples():
            left = s.longitude > s.clon                      # keeps the label over its own cell
            # a close neighbor to the east would overlap: put the label below the point
            below = ((inside.longitude - s.longitude).between(0.01, 1.2)
                     & ((inside.latitude - s.latitude).abs() < 0.12)).any()
            ax.annotate(label_text(s.station), (s.longitude, s.latitude), zorder=6, fontsize=8,
                        xytext=(-5 if left else 5, -5 if below else 4), textcoords="offset points",
                        ha="right" if left else "left", va="top" if below else "baseline",
                        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.6})
        ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
        ax.xaxis.set_major_locator(plt.MultipleLocator(1))
        ax.yaxis.set_major_locator(plt.MultipleLocator(1))
        ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'W' if v < 0 else 'E'}")
        ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'S' if v < 0 else 'N' if v else ''}")
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=axs[0, -1], shrink=0.6,
                 label="Mean elevation of the grid cell (m)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
