"""Quality-control metrics (after DynaPIN's QualityControl module).

Per frame: backbone RMSD (complex / antibody / antigen, each self-fitted),
radius of gyration, CAPRI interface metrics (iRMSD, LRMSD, Fnat, Fnonnat) and
DockQ against the starting structure. Per residue: C-alpha RMSF.
"""
from __future__ import annotations

import mdtraj as md
import numpy as np
import pandas as pd

from .geometry import candidate_residue_pairs
from .traj import System, time_ns

BB = ("N", "CA", "C", "O")


def _bb(top: md.Topology, atoms: np.ndarray) -> np.ndarray:
    s = set(atoms.tolist())
    return np.array([a.index for a in top.atoms if a.name in BB and a.index in s])


def _heavy(top, atoms):
    s = set(atoms.tolist())
    return np.array([a.index for a in top.atoms if a.element.symbol != "H" and a.index in s])


def reference_interface(sysm: System, cutoff_A: float) -> tuple[np.ndarray, np.ndarray]:
    """Residues (any heavy atom within cutoff of the partner) in the reference."""
    top = sysm.top
    pairs = candidate_residue_pairs([sysm.ref], top, _heavy(top, sysm.ab_atoms),
                                    _heavy(top, sysm.ag_atoms), cutoff_A / 10.0)
    return np.unique(pairs[:, 0]), np.unique(pairs[:, 1])


def native_contacts(sysm: System, cutoff_A: float) -> np.ndarray:
    top = sysm.top
    return candidate_residue_pairs([sysm.ref], top, _heavy(top, sysm.ab_atoms),
                                   _heavy(top, sysm.ag_atoms), cutoff_A / 10.0)


def dockq(fnat, irms, lrms):
    return (fnat + 1.0 / (1.0 + (irms / 1.5) ** 2) + 1.0 / (1.0 + (lrms / 8.5) ** 2)) / 3.0


def qc_timeseries(sysm: System, t: md.Trajectory, cfg) -> pd.DataFrame:
    an = cfg["analysis"]
    top = sysm.top
    all_bb = _bb(top, np.arange(top.n_atoms))
    ab_bb, ag_bb = _bb(top, sysm.ab_atoms), _bb(top, sysm.ag_atoms)

    df = pd.DataFrame({"time_ns": time_ns(t)})
    df["rmsd_complex_A"] = 10 * md.rmsd(t, sysm.ref, atom_indices=all_bb)
    df["rmsd_antibody_A"] = 10 * md.rmsd(t, sysm.ref, atom_indices=ab_bb)
    df["rmsd_antigen_A"] = 10 * md.rmsd(t, sysm.ref, atom_indices=ag_bb)
    ca = top.select("name CA")
    df["rg_complex_A"] = 10 * md.compute_rg(t.atom_slice(ca))

    # CAPRI: receptor = larger partner, ligand = smaller
    rec_bb, lig_bb = (ab_bb, ag_bb) if len(ab_bb) >= len(ag_bb) else (ag_bb, ab_bb)
    ab_if, ag_if = reference_interface(sysm, an["interface_cutoff_A"])
    if_res = set(ab_if.tolist()) | set(ag_if.tolist())
    if_bb = np.array([a.index for a in top.atoms if a.name in BB and a.residue.index in if_res])
    df["irmsd_A"] = 10 * md.rmsd(t, sysm.ref, atom_indices=if_bb)

    tt = t.slice(np.arange(t.n_frames), copy=True)
    tt.superpose(sysm.ref, atom_indices=rec_bb)
    diff = tt.xyz[:, lig_bb] - sysm.ref.xyz[0, lig_bb]
    df["lrmsd_A"] = 10 * np.sqrt((diff ** 2).sum(-1).mean(-1))

    nat = native_contacts(sysm, an["native_contact_cutoff_A"])
    cut = an["native_contact_cutoff_A"] / 10.0
    if len(nat):
        d_nat, _ = md.compute_contacts(t, nat, scheme="closest-heavy", periodic=False)
        df["fnat"] = (d_nat <= cut).mean(1)
        # non-native: contacts present in frame but absent in reference
        cand = candidate_residue_pairs([t], top, _heavy(top, sysm.ab_atoms),
                                       _heavy(top, sysm.ag_atoms), cut)
        natset = {tuple(p) for p in nat.tolist()}
        nonnat = np.array([p for p in cand.tolist() if tuple(p) not in natset])
        if len(nonnat):
            d_nn, _ = md.compute_contacts(t, nonnat, scheme="closest-heavy", periodic=False)
            n_nn = (d_nn <= cut).sum(1)
        else:
            n_nn = np.zeros(t.n_frames)
        n_tot = (d_nat <= cut).sum(1) + n_nn
        df["fnonnat"] = np.where(n_tot > 0, n_nn / np.maximum(n_tot, 1), 0.0)
    else:
        df["fnat"] = np.nan
        df["fnonnat"] = np.nan
    df["dockq"] = dockq(df["fnat"], df["irmsd_A"], df["lrmsd_A"])
    return df


def rmsf(sysm: System, t: md.Trajectory) -> pd.DataFrame:
    """C-alpha RMSF; antibody and antigen each fitted on their own C-alphas so the
    value reflects internal flexibility rather than rigid-body motion."""
    top = sysm.top
    rows = []
    for group, atoms in (("antibody", sysm.ab_atoms), ("antigen", sysm.ag_atoms)):
        s = set(atoms.tolist())
        ca = np.array([a.index for a in top.atoms if a.name == "CA" and a.index in s])
        tt = t.slice(np.arange(t.n_frames), copy=True)
        tt.superpose(tt, frame=0, atom_indices=ca)
        mean = tt.xyz[:, ca].mean(0)
        # refit once on the average structure for a less frame-0-biased reference
        avg = md.Trajectory(tt.xyz[:1].copy(), top)
        avg.xyz[0, ca] = mean
        tt.superpose(avg, atom_indices=ca)
        val = 10 * np.sqrt(((tt.xyz[:, ca] - tt.xyz[:, ca].mean(0)) ** 2).sum(-1).mean(0))
        for idx, v in zip(ca, val):
            rows.append({"res_index": top.atom(idx).residue.index, "rmsf_A": float(v)})
    return pd.DataFrame(rows)
