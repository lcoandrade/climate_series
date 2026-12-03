"""Checks of the analysis methods on synthetic data and on the input files."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from climate_series.config import load_config
from climate_series.decomposition import decompose
from climate_series.io import list_stations, load_station, load_variable, read_metadata
from climate_series.memory import long_term_memory, subseries_sizes
from climate_series.spectral import dominant_periods
from climate_series.stations import grid_cell

ROOT = Path(__file__).resolve().parents[1]
N = 14_611


def test_fft_finds_known_periods():
    t = np.arange(N)
    x = 3 * np.sin(2 * np.pi * t / 365.25) + 1 * np.sin(2 * np.pi * t / 182.6)
    periods = dominant_periods(x, 5)
    assert any(364 <= p <= 366 for p in periods[:2])
    assert any(181 <= p <= 184 for p in periods[:2])


def test_subseries_sizes_match_equation_3():
    levels, sizes = subseries_sizes(N, 3)  # k_max = int(log2(N/2)) = 12
    assert levels[0] == 3 and levels[-1] == 11
    assert list(sizes[0]) == [2 ** 9, 2 ** 10, 2 ** 11, 2 ** 12]
    assert sizes[-1][0] == 2 and sizes[-1][-1] == 2 ** 12


def test_white_noise_has_no_memory():
    x = np.random.default_rng(0).normal(size=8192)
    mem = long_term_memory(x, 3, "poly")
    assert 0.45 < np.mean(mem.hurst_rs) < 0.6
    # The last level includes 2-day boxes, where DFA with an ordinary
    # least-squares fit is biased (alpha ~ 2.2). RANSAC discards that point.
    assert 0.4 < np.mean(mem.alpha_dfa[:-1]) < 0.6
    assert 0.4 < np.mean(long_term_memory(x, 3, "RANSAC", seed=0).alpha_dfa) < 0.6


def test_dfa_is_reproducible_with_seed():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(size=4096)) * 0.01 + rng.normal(size=4096)
    assert (long_term_memory(x, 3, "RANSAC", seed=42).alpha_dfa
            == long_term_memory(x, 3, "RANSAC", seed=42).alpha_dfa)


def test_mstl_recovers_linear_trend():
    t = np.arange(4 * 365)
    y = 0.001 * t + np.sin(2 * np.pi * t / 365) + np.random.default_rng(3).normal(0, 0.1, len(t))
    s = pd.Series(y, index=pd.date_range("2000-01-01", periods=len(t)))
    assert decompose(s, [365]).variation == pytest.approx(0.001 * (len(t) - 1), rel=0.1)


def test_grid_cell_groups_points_of_the_same_cell():
    assert grid_cell(-1.2516, -78.6238, 0.5, 0.625) == grid_cell(-1.6607, -78.6595, 0.5, 0.625)
    assert grid_cell(-1.2516, -78.6238, 0.5, 0.625) != grid_cell(-0.9331, -78.6176, 0.5, 0.625)


def test_header_length_is_detected(tmp_path):
    """POWER headers grow with the number of parameters requested."""
    csv = tmp_path / "x.csv"
    csv.write_text(
        "-BEGIN HEADER-\nNASA/POWER test\nLocation: Latitude  -1.0   Longitude -78.0 \n"
        "Elevation from MERRA-2: Average for 0.5 x 0.625 degree lat/lon region = 100.0 meters\n"
        "Parameter(s): \nT2M             Temperature at 2 Meters (C) \n"
        "PRECTOTCORR     Precipitation Corrected (mm/day) \n-END HEADER-\n"
        "YEAR,DOY,T2M,PRECTOTCORR\n2000,1,20.0,-999\n2000,2,21.0,3.5\n")
    meta = read_metadata(csv)
    assert list(meta.variables) == ["T2M", "PRECTOTCORR"]
    assert len(load_variable(csv, "T2M")) == 2
    assert len(load_variable(csv, "PRECTOTCORR")) == 1   # -999 removed
    with pytest.raises(KeyError):
        load_variable(csv, "RH2M")


def test_header_of_newer_power_versions(tmp_path):
    """Recent POWER files write the header fields in lower case."""
    csv = tmp_path / "y.csv"
    csv.write_text(
        "-BEGIN HEADER-\nNASA/POWER Source Native Resolution Daily Data \n"
        "Dates (month/day/year): 01/01/1984 through 01/01/2024 in LST\n"
        "Location: latitude  -0.9917   longitude -77.7 \n"
        "elevation from MERRA-2: Average for 0.5 x 0.625 degree lat/lon region = 713.49 meters\n"
        "parameter(s):\nT2M     Temperature at 2 Meters (C) \n-END HEADER-\n"
        "YEAR,DOY,T2M\n1984,1,24.0\n")
    meta = read_metadata(csv)
    assert (meta.latitude, meta.longitude, meta.cell_elevation_m) == (-0.9917, -77.7, 713.49)
    assert list(meta.variables) == ["T2M"]


@pytest.mark.parametrize("config", sorted((ROOT / "config").glob("*.yaml")))
def test_input_files_contain_the_configured_variables(config):
    cfg = load_config(config, root=ROOT)
    for f in list_stations(cfg.data_dir):
        d = load_station(f)
        for v in cfg["variables"]:
            assert v in d.columns
            assert d[v].notna().mean() > 0.9
