"""Trajectory loading, PBC clean-up and superposition.

Works on this pipeline's own output (md/rep*/prod_*.xtc + prep/complex_H.pdb)
or on external trajectories declared in ``analysis.external``::

    analysis:
      external:
        topology: path/to/protein.pdb
        replicas:
          rep0: [run1/part1.xtc, run1/part2.xtc]
          rep1: [run2/traj.dcd]
        timestep_ps: 100        # only if the format carries no time

External trajectories should contain protein atoms only and molecules made
whole (e.g. ``gmx trjconv -pbc mol``); the complex is re-assembled here.
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from pathlib import Path

import mdtraj as md
import numpy as np
import pandas as pd

from .config import Config

log = logging.getLogger(__name__)


@dataclass
class System:
    top: md.Topology
    residues: pd.DataFrame            # prep/residues.csv
    ref: md.Trajectory                # reference (starting) structure, protein only
    ab_atoms: np.ndarray
    ag_atoms: np.ndarray

    def res_atoms(self, res_index: int) -> np.ndarray:
        return np.array([a.index for a in self.top.residue(res_index).atoms])

    def group_residues(self, group: str) -> np.ndarray:
        return self.residues.loc[self.residues.group == group, "res_index"].to_numpy()


def _protein_only(t: md.Trajectory) -> md.Trajectory:
    sel = t.topology.select("protein")
    return t.atom_slice(sel) if len(sel) < t.n_atoms else t


def load_system(cfg: Config) -> System:
    ext = cfg["analysis"].get("external")
    if ext:
        from .prep import annotate_external_topology

        ref = _protein_only(md.load(ext["topology"]))
        table_path = cfg.path("prep", "residues.csv")
        residues = annotate_external_topology(cfg, ref.topology)
        residues.to_csv(table_path, index=False)
    else:
        ref = _protein_only(md.load(str(cfg.path("prep", "complex_H.pdb"))))
        residues = pd.read_csv(cfg.path("prep", "residues.csv"), keep_default_na=False)
    if ref.n_residues != len(residues):
        raise RuntimeError(f"Topology has {ref.n_residues} residues but residues.csv has "
                           f"{len(residues)}; re-run prep.")
    top = ref.topology
    group_of = residues.set_index("res_index")["group"]
    ab = np.array([a.index for a in top.atoms if group_of[a.residue.index] == "antibody"])
    ag = np.array([a.index for a in top.atoms if group_of[a.residue.index] == "antigen"])
    return System(top=top, residues=residues, ref=ref, ab_atoms=ab, ag_atoms=ag)


def _replica_files(cfg: Config) -> dict[str, list[Path]]:
    ext = cfg["analysis"].get("external")
    if ext:
        return {k: [Path(f) for f in v] for k, v in ext["replicas"].items()}
    out = {}
    for rdir in sorted(cfg.outdir.joinpath("md").glob("rep*")):
        files = sorted(f for f in rdir.glob("prod_*.xtc") if not f.name.endswith("_full.xtc")
                       and f.with_suffix(".done").exists())
        if files:
            out[rdir.name] = files
    return out


def _full_files(cfg: Config, rep: str) -> list[Path]:
    rdir = cfg.outdir / "md" / rep
    return sorted(f for f in rdir.glob("prod_*_full.xtc")
                  if (rdir / f.name.replace("_full.xtc", ".done")).exists())


def recenter_complex(traj: md.Trajectory, anchor: np.ndarray, groups: list[np.ndarray]) -> None:
    """Translate each group by lattice vectors so that its centroid is closest to
    the anchor centroid (works for any triclinic box). In place."""
    if traj.unitcell_vectors is None:
        return
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)  # (27,3)
    xyz = traj.xyz
    for f in range(traj.n_frames):
        box = traj.unitcell_vectors[f]               # rows = a, b, c
        lattice = shifts @ box                        # (27,3)
        c_anchor = xyz[f, anchor].mean(0)
        for g in groups:
            c = xyz[f, g].mean(0)
            best = lattice[np.argmin(np.linalg.norm(c + lattice - c_anchor, axis=1))]
            if np.any(best):
                xyz[f, g] += best


def chain_atom_groups(sysm: System) -> list[np.ndarray]:
    return [np.array([a.index for a in ch.atoms]) for ch in sysm.top.chains]


def load_replicas(cfg: Config, sysm: System, full_system: bool = False) -> dict[str, md.Trajectory]:
    """Load, trim equilibration, stride, re-assemble the complex and superpose on
    the antibody C-alpha atoms of the reference."""
    an = cfg["analysis"]
    files = _replica_files(cfg)
    if not files:
        raise FileNotFoundError("No production trajectories found (md/rep*/prod_*.xtc)")
    out = {}
    ab_ca = sysm.top.select("name CA and index " + " ".join(map(str, sysm.ab_atoms)))
    chains = chain_atom_groups(sysm)
    anchor = max(chains, key=len)
    for rep, fl in files.items():
        if full_system:
            fl = _full_files(cfg, rep)
            if not fl:
                continue
            top = md.load_topology(str(cfg.path("md", "solvated.pdb")))
            t = md.load([str(f) for f in fl], top=top)
        else:
            t = md.load([str(f) for f in fl], top=sysm.top)
        dt = cfg["analysis"].get("external", {}).get("timestep_ps") if an.get("external") else None
        if dt:
            t.time = np.arange(t.n_frames) * float(dt)
        elif t.n_frames > 1 and np.allclose(t.time, t.time[0]):
            t.time = np.arange(t.n_frames) * cfg["md"]["report_interval_ps"]
        keep = t.time >= t.time[0] + an["skip_ns"] * 1000.0
        max_ns = an.get("max_ns")
        if max_ns:
            # Cap the window so replicas of unequal length are compared over the
            # same simulated time. Without this an interim comparison rewards
            # whichever system the queue happened to start first.
            keep &= t.time <= t.time[0] + float(max_ns) * 1000.0
        if keep.sum() < 2:
            log.warning("%s: fewer than 2 frames in window skip_ns=%s max_ns=%s; keeping all",
                        rep, an["skip_ns"], max_ns)
            keep[:] = True
        else:
            w = t.time[keep]
            log.info("%s: window %.1f-%.1f ns (%d frames)",
                     rep, w[0] / 1000.0, w[-1] / 1000.0, keep.sum())
        t = t[np.where(keep)[0][:: int(an["stride"])]]
        if full_system:
            # protein atoms come first in the solvated topology
            recenter_complex(t, anchor, [g for g in chains if g is not anchor])
        else:
            recenter_complex(t, anchor, [g for g in chains if g is not anchor])
        t.superpose(sysm.ref, atom_indices=ab_ca, ref_atom_indices=ab_ca)
        out[rep] = t
        log.info("%s: %d frames, %.1f-%.1f ns", rep, t.n_frames, t.time[0] / 1000, t.time[-1] / 1000)
    return out


def time_ns(t: md.Trajectory) -> np.ndarray:
    return t.time / 1000.0
