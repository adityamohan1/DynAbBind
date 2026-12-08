"""Configuration: one YAML file drives every stage.

Unspecified keys fall back to DEFAULTS below, so a minimal config only needs
``system.input_pdb`` and ``project.outdir``.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "project": {"name": "complex", "outdir": "results"},
    "system": {
        "input_pdb": None,
        # Chain roles. Leave them null to auto-detect with ANARCI.
        "heavy_chains": None,
        "light_chains": None,
        "scfv_chains": None,             # single chain carrying both VH and VL
        "antigen_chains": None,
        "numbering_scheme": "imgt",      # imgt | kabat | chothia (CDR definitions follow the scheme)
        "keep_waters": False,            # keep crystallographic waters
        "add_missing_residues": "internal",  # none | internal | all
        "ph": 7.4,
        "mutations": [],                 # e.g. ["B:Y101A", "A:W92A"] (applied by PDBFixer in prep)
    },
    "md": {
        "forcefield": ["amber14-all.xml", "amber14/tip3pfb.xml"],
        "water_model": "tip3p",          # passed to Modeller.addSolvent
        "box_shape": "dodecahedron",     # cube | dodecahedron | octahedron
        "padding_nm": 1.0,
        "ionic_strength_M": 0.15,
        "temperature_K": 300.0,
        "pressure_bar": 1.0,
        "timestep_fs": 4.0,              # with hydrogen mass repartitioning
        "hydrogen_mass_amu": 1.5,
        "friction_per_ps": 1.0,
        "nonbonded_cutoff_nm": 1.0,
        "platform": "auto",              # auto | CUDA | OpenCL | CPU
        "precision": "mixed",
        "minimize_max_iter": 5000,
        "heat_ps": 200.0,
        "equil_nvt_ps": 500.0,
        "equil_npt_ps": 2000.0,
        "restraint_k_kj": 1000.0,        # kJ/mol/nm^2 on heavy atoms, scaled down during NPT
        "production_ns": 100.0,
        "chunk_ns": 10.0,                # production written in restartable chunks
        "report_interval_ps": 100.0,     # protein-only XTC frame interval
        "full_system_interval_ps": 0.0,  # >0 also writes solvent (needed for water bridges)
        "replicas": 3,
        "seed": 2026,
    },
    "analysis": {
        "skip_ns": 10.0,                 # equilibration window dropped from statistics
        "max_ns": None,                  # cap the analysed window (None = to the end of
                                         # each replica). Set it to compare replicas or
                                         # systems of unequal length over equal time.
        "stride": 1,
        "contact_cutoff_A": 4.5,         # mdciao default, closest heavy atom
        "native_contact_cutoff_A": 5.0,  # CAPRI Fnat
        "interface_cutoff_A": 10.0,      # CAPRI iRMSD interface definition
        "persistent_frac": 0.5,          # DynaPIN default dynamic-interface threshold
        "min_freq": 0.10,                # contacts below this are not plotted
        "sasa_stride": 5,                # SASA is the slowest analysis
        "sasa_probe_nm": 0.14,
        "energy_stride": 2,
        "energy_dielectric": "distance", # 'distance' (eps=4r) or a number
        "energy_cutoff_A": 12.0,
        "mmgbsa": True,
        "mmgbsa_stride": 10,
        "dssp": True,
        "interactions": {
            # getcontacts geometric criteria (defaults from get_dynamic_contacts.py)
            "hbond_dist_A": 3.5,
            "hbond_angle_deg": 70.0,     # max deviation of D-H...A from linear
            "sb_dist_A": 4.0,
            "pc_dist_A": 6.0,
            "pc_angle_deg": 60.0,
            "ps_dist_A": 7.0,
            "ps_angle_deg": 30.0,
            "ps_psi_deg": 45.0,
            "ts_dist_A": 5.0,
            "ts_angle_deg": 30.0,
            "ts_psi_deg": 45.0,
            "vdw_epsilon_A": 0.5,
            "water_bridge_dist_A": 3.5,
        },
    },
    "figures": {
        "formats": ["pdf", "svg", "png"],
        "dpi": 600,
        "font": "Arial",
        "font_size": 7,
        "palette": "npg",                # npg (Nature-style, validated) | classic
        "top_n": 20,
        "render_structure": True,
        "closeups": 4,                   # residue-level close-up panels
        "alignment_loop": "CDR-H3",      # loop highlighted in alignment panels
        "overview_style": "classic",     # panel a of fig14: classic | translucent | glow
        "silhouettes": 0.85,             # outline opacity on surface scenes (0 = off)
        "glow": True,                    # also render the glow view (fig17 compares styles)
        "pymol_executable": None,        # auto-detect
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Config(dict):
    """dict with attribute-free helpers for paths."""

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides) -> "Config":
        user = {}
        base_dir = Path.cwd()
        if path is not None:
            path = Path(path)
            base_dir = path.parent.resolve()
            with open(path) as fh:
                user = yaml.safe_load(fh) or {}
        cfg = cls(_merge(DEFAULTS, user))
        cfg = cls(_merge(cfg, overrides))
        cfg["_base_dir"] = str(base_dir)
        # resolve relative paths against the config file location
        for sect, key in [("system", "input_pdb"), ("project", "outdir")]:
            val = cfg[sect].get(key)
            if val and not Path(val).is_absolute():
                cfg[sect][key] = str((base_dir / val).resolve())
        return cfg

    # ---- canonical output layout -------------------------------------------------
    @property
    def outdir(self) -> Path:
        return Path(self["project"]["outdir"])

    def path(self, *parts) -> Path:
        p = self.outdir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def dump(self, path: Path) -> None:
        clean = {k: v for k, v in self.items() if not k.startswith("_")}
        with open(path, "w") as fh:
            yaml.safe_dump(clean, fh, sort_keys=False)


def write_json(obj, path: Path) -> None:
    # Temp file plus rename: a reader never sees a half-written JSON document.
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "w") as fh:
            json.dump(obj, fh, indent=2, default=str)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_json(path: Path):
    with open(path) as fh:
        return json.load(fh)
