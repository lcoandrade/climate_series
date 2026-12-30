"""Response to ENSO at the INAMHI stations and in the POWER cells that contain them.

    uv run python scripts/station_comparison/enso_inamhi.py data_dir [--simulations N]

Reads inamhi_power_monthly.csv and inamhi_vs_power.csv, written by
compare_inamhi.py, and the station elevations in data/raw/inamhi_yearbooks/. Both sources use the same months of 1994-2013. The monthly
climatology and the linear trend are removed by regression from the
temperature and from the Oceanic Nino Index (ONI), over the months available
at each station. The ONI leads the temperature by 0 to 12 months.

The p-values come from surrogates of the ONI of 1950 to the present, with the
same spectrum and random phases. The temperatures are not changed, so gaps,
autocorrelation and correlation between stations are kept.

The two sources are compared at a fixed lag for each region, the one found in
the 21 cells of the article in 1984-2023 (climate_indices.py).

Regions: Galapagos; Sierra, for stations above 1200 m; below that, Coast or
Amazon, west or east of the Andes. No station lies between 1100 m (Zaruma) and
1453 m (Malacatos), so any limit in that interval gives the same regions, and
79 W separates the lowland stations of the two sides.

The regional results are repeated without the 1997-98 El Nino, with the limit
of the Sierra at 1000 and 1500 m, without the transition stations (1000 to
2000 m), and without the stations more than 1000 m above or below the mean
elevation of their cell. That elevation comes from the POWER API and is kept
in power_elevation.csv.

Outputs: enso_stations.csv, enso_regions.csv and enso_lags.csv.
"""
import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from climate_indices import read_oni  # noqa: E402
from common import YEARBOOKS  # noqa: E402
from fft_red_noise import p_value  # noqa: E402

LAGS = np.arange(13)
REGION_LAG = {"Coast": 1, "Sierra": 2, "Amazon": 4, "Galapagos": 0}
MONTHS = pd.period_range("1994-01", "2013-12", freq="M")
EL_NINO_1997 = (MONTHS >= "1997-05") & (MONTHS <= "1998-06")


def region(longitude: float, elevation: float, limit: float = 1200) -> str:
    if longitude < -85:
        return "Galapagos"
    if elevation > limit:
        return "Sierra"
    return "Coast" if longitude < -79 else "Amazon"


def cell_elevation(site: tuple[float, float]) -> float:
    """Mean elevation (m) of the POWER cell that contains the latitude and longitude."""
    url = ("https://power.larc.nasa.gov/api/temporal/climatology/point?parameters=T2M&community=AG"
           f"&latitude={site[0]:.4f}&longitude={site[1]:.4f}&format=JSON")
    with urllib.request.urlopen(url, timeout=60) as answer:
        return json.load(answer)["geometry"]["coordinates"][2]


def surrogates(index: pd.Series, simulations: int, seed: int = 42, months: pd.PeriodIndex = MONTHS) -> np.ndarray:
    """Observed index in the first column, then phase-randomized series, for ``months`` and the 12 months before."""
    n = len(months) + LAGS[-1]
    observed = index.reindex(pd.period_range(months[0] - LAGS[-1], months[-1], freq="M")).to_numpy()
    values = index.to_numpy()[:len(index) // 2 * 2]
    spectrum = np.fft.rfft(values - values.mean())
    phases = np.random.default_rng(seed).uniform(0, 2 * np.pi, (simulations, len(spectrum)))
    random = np.fft.irfft(np.abs(spectrum) * np.exp(1j * phases), len(values), axis=1)
    return np.column_stack([observed, random[:, :n].T])


def responses(y: np.ndarray, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlation and slope for each lag and column of ``index``."""
    ok = np.isfinite(y)
    t = np.arange(len(y))
    design = np.column_stack([np.eye(12)[t % 12], t / len(y)])[ok]
    q = np.linalg.qr(design[:, np.abs(design).sum(axis=0) > 0])[0]
    x = y[ok] - q @ (q.T @ y[ok])
    r, slope = [], []
    for lag in LAGS:
        z = index[LAGS[-1] - lag:len(index) - lag][ok]
        z = z - q @ (q.T @ z)
        zz, zx = (z ** 2).sum(axis=0), x @ z
        slope.append(zx / zz)
        r.append(zx / np.sqrt(zz * (x @ x)))
    return np.array(r), np.array(slope)


def analyze(station: np.ndarray, power: np.ndarray, regions: list[str], index: np.ndarray):
    """Tables by station, region and lag. Columns of the inputs are stations."""
    regions = np.array(regions)
    sources = {"station": station, "power": power, "difference": station - power}
    r, slope = {}, {}
    for name, data in sources.items():
        both = [responses(data[:, j], index) for j in range(data.shape[1])]
        r[name], slope[name] = (np.stack([b[i] for b in both], axis=1) for i in (0, 1))   # lag, series, index

    table = pd.DataFrame({"region": regions, "months": np.isfinite(station).sum(axis=0)})
    for name in ("station", "power"):
        top = np.abs(r[name]).max(axis=0)
        lag = np.abs(r[name][:, :, 0]).argmax(axis=0)
        table[f"{name}_lag"] = LAGS[lag]
        table[f"{name}_r"] = r[name][lag, np.arange(len(regions)), 0]
        table[f"{name}_p"] = p_value(top[:, 1:].T, top[:, 0])
        table[f"{name}_p_fdr"] = multipletests(table[f"{name}_p"], method="fdr_bh")[1]
    fixed = np.array([REGION_LAG[g] for g in regions])
    for name in sources:
        b = slope[name][fixed, np.arange(len(regions))]
        table[f"{name}_slope"] = b[:, 0]
        table[f"{name}_slope_p"] = p_value(np.abs(b[:, 1:]).T, np.abs(b[:, 0]))

    rows, lags = [], []
    for g in REGION_LAG:
        members = regions == g
        row = {"region": g, "stations": members.sum(), "lag": REGION_LAG[g]}
        for name in sources:
            b = slope[name][REGION_LAG[g], members].mean(axis=0)
            row[f"{name}_slope"], row[f"{name}_se"] = b[0], b[1:].std()
            row[f"{name}_p"] = p_value(np.abs(b[1:]), np.abs(b[0]))
            if name != "difference":
                mean_r = r[name][:, members].mean(axis=1)
                row[f"{name}_r"] = mean_r[REGION_LAG[g], 0]
                row[f"{name}_best_lag"] = LAGS[np.abs(mean_r[:, 0]).argmax()]
                row[f"{name}_significant"] = (table[f"{name}_p_fdr"][members] < 0.05).sum()
                lags += [{"region": g, "source": name, "lag": k, "mean_r": mean_r[i, 0]} for i, k in enumerate(LAGS)]
        rows.append(row)
    return table, pd.DataFrame(rows), pd.DataFrame(lags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--simulations", type=int, default=5000)
    args = ap.parse_args()
    pairs = pd.read_csv(args.data_dir / "inamhi_power_monthly.csv", parse_dates=["month"])
    pairs["month"] = pairs.month.dt.to_period("M")
    wide = {k: pairs.pivot(index="month", columns="code", values=k).reindex(MONTHS) for k in ("station", "power")}
    sites = pd.read_csv(args.data_dir / "inamhi_vs_power.csv").set_index("code").loc[wide["station"].columns]
    elevation = pd.read_csv(YEARBOOKS / "inamhi_coordinates.csv").set_index("code").elevation.loc[sites.index]
    cells = args.data_dir / "power_elevation.csv"
    if not cells.exists():
        with ThreadPoolExecutor(4) as pool:
            found = list(pool.map(cell_elevation, zip(sites.latitude, sites.longitude)))
        pd.DataFrame({"code": sites.index, "cell_elevation": found}).to_csv(cells, index=False)
    gap = elevation - pd.read_csv(cells).set_index("code").cell_elevation.loc[sites.index]

    index = surrogates(read_oni(ROOT / "data/indices/oni.ascii.txt"), args.simulations)
    everything = np.ones(len(sites), bool)
    results = []
    for label, limit, chosen in (("all stations", 1200, everything),
                                 ("Sierra above 1000 m", 1000, everything),
                                 ("Sierra above 1500 m", 1500, everything),
                                 ("without 1000-2000 m", 1200, ~elevation.between(1000, 2000).to_numpy()),
                                 ("within 1000 m of the cell", 1200, (gap.abs() <= 1000).to_numpy())):
        regions = [region(lon, z, limit) for lon, z in zip(sites.longitude[chosen], elevation[chosen])]
        for months, keep in (("1994-2013", np.ones(len(MONTHS), bool)), ("without 1997-98", ~EL_NINO_1997)):
            station, power = (np.where(keep[:, None], wide[k].to_numpy()[:, chosen], np.nan) for k in ("station", "power"))
            table, by_region, lags = analyze(station, power, regions, index)
            by_region.insert(0, "months", months)
            by_region.insert(0, "grouping", label)
            results.append(by_region)
            if len(results) == 1:
                table.insert(0, "code", sites.index)
                table.insert(1, "name", sites.station.to_numpy())
                table.insert(2, "elevation", elevation.to_numpy())
                table.insert(3, "elevation_above_cell", gap.to_numpy())
                table.round(4).to_csv(args.data_dir / "enso_stations.csv", index=False)
                lags.round(4).to_csv(args.data_dir / "enso_lags.csv", index=False)
    results = pd.concat(results)
    results.round(4).to_csv(args.data_dir / "enso_regions.csv", index=False)
    print(results[["grouping", "months", "region", "stations", "station_slope", "power_slope",
                   "difference_slope", "difference_p"]].round(3).to_string(index=False))
