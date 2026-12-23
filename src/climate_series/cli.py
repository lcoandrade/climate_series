"""Command line interface.

    climate-series run --config config/paper.yaml       # all analyses
    climate-series stations --config config/paper.yaml  # table of input files
    climate-series map --config config/paper.yaml       # map of the locations and grid cells
    climate-series variables --config config/paper.yaml # variables available in the files
"""
from __future__ import annotations

import argparse
import logging
import warnings

from .config import load_config


def _quiet_libraries(verbose: bool) -> None:
    """Hide warnings raised inside nolds, scikit-learn and matplotlib.

    They concern internal choices of those libraries (lag selection, R^2 of
    RANSAC subsamples, font cache) and repeat for every station. Warnings
    of this package are kept. Use --verbose to see everything.
    """
    if verbose:
        return
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    for module in ("nolds", "sklearn", "statsmodels"):
        warnings.filterwarnings("ignore", module=module)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="climate-series", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verbose", action="store_true", help="show warnings of the libraries")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run all the analyses for every file")
    run.add_argument("--config", required=True)
    run.add_argument("--stations", nargs="*", help="process only these files (names without .csv)")
    run.add_argument("--variables", nargs="*", help="override the variables of the configuration")
    run.add_argument("--skip-lyapunov", action="store_true",
                     help="skip the Lyapunov exponent, which is the slowest step")
    run.add_argument("--start", help="first day to analyze (YYYY-MM-DD)")
    run.add_argument("--end", help="last day to analyze (YYYY-MM-DD)")
    run.add_argument("--output", help="override output_dir of the configuration")

    st = sub.add_parser("stations", help="write the table of input files")
    st.add_argument("--config", required=True)

    mp = sub.add_parser("map", help="draw the locations and their grid cells")
    mp.add_argument("--config", required=True)

    var = sub.add_parser("variables", help="list the variables available in the input files")
    var.add_argument("--config", required=True)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _quiet_libraries(args.verbose)
    cfg = load_config(args.config)

    if args.cmd == "run":
        from .pipeline import run_all
        if args.variables:
            cfg.raw["variables"] = args.variables
        if args.start or args.end:
            cfg.raw["period"] = {"start": args.start, "end": args.end}
        if args.output:
            cfg.raw["output_dir"] = args.output
        print(run_all(cfg, args.stations, args.skip_lyapunov).to_string(index=False))

    elif args.cmd == "stations":
        from .stations import station_table
        g = cfg["grid"]
        target = cfg.resolve(cfg["stations_table"])
        table = station_table(cfg.data_dir, cfg["variables"], g["lat_step"], g["lon_step"], target)
        table.to_csv(target, index=False)
        print(table.to_string(index=False))

    elif args.cmd == "map":
        from .map import station_map
        g = cfg["grid"]
        target = cfg.output_dir / f"map.{cfg['plots']['format']}"
        station_map(cfg.resolve(cfg["stations_table"]), cfg.resolve(cfg["map"]["outlines"]),
                    g["lat_step"], g["lon_step"], target)
        print(target)

    elif args.cmd == "variables":
        from .io import list_stations, read_metadata
        meta = read_metadata(list_stations(cfg.data_dir)[0])
        for name, desc in meta.variables.items():
            print(f"{name:14s} {desc}")


if __name__ == "__main__":
    main()
