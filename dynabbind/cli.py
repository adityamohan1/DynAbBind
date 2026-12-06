"""Command line:  dynabbind <stage> -c config.yaml

stages:   prep | simulate | analyze | figures | structures | all
variants: dynabbind variants -c wt/config.yaml -m B:Y101A -m "A:W92A,B:D100A"
compare:  dynabbind compare  -c variants/compare.yaml
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from .config import Config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dynabbind", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prep", "simulate", "analyze", "figures", "structures", "all",
                                      "variants", "compare"])
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("-r", "--replicas", type=int, nargs="*",
                    help="simulate only these replica indices (e.g. from a SLURM array)")
    ap.add_argument("-m", "--mutations", action="append", default=[],
                    help="variants: one mutation set per flag, comma-separated within a set")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    if a.stage in ("variants", "compare"):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
        from . import compare
        if a.stage == "variants":
            if not a.mutations:
                ap.error("variants needs at least one -m")
            compare.make_variants(a.config, a.mutations)
        else:
            compare.run_compare(a.config)
        return

    cfg = Config.load(a.config)
    cfg.outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(cfg.outdir / f"dynabbind_{a.stage}.log")])
    cfg.dump(cfg.outdir / "config_used.yaml")
    t0 = time.time()
    logging.getLogger("fontTools").setLevel(logging.WARNING)

    if a.stage in ("prep", "all"):
        from .prep import run_prep
        run_prep(cfg)
    if a.stage in ("simulate", "all"):
        from .simulate import run_simulation
        run_simulation(cfg, a.replicas)
    if a.stage in ("analyze", "all"):
        from .analyze import run_analysis
        run_analysis(cfg)
    if a.stage in ("figures", "all"):
        from .plots.figures import make_all
        make_all(cfg)
    if a.stage == "structures":          # structure renders only (fast iteration)
        from .plots.figures import Results
        from .plots.structure import render_structure
        render_structure(cfg, Results(cfg.outdir, cfg))
    logging.getLogger("dynabbind").info("%s finished in %.1f min", a.stage, (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
