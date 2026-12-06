"""Solvent accessibility, Levy interface classes and secondary structure
(after DynaPIN's ResidueBased module).

Levy (2010) J Mol Biol 403:660 classification, evaluated per frame with
relative ASA (rASA, Tien et al. 2013 theoretical maxima):

  interface residue (ΔASA > 1 Å² on binding):
     support  rASA_monomer < 25 %
     core     rASA_monomer ≥ 25 %  and  rASA_complex < 25 %
     rim      rASA_complex ≥ 25 %
  non-interface:
     interior rASA_complex < 25 %      surface  rASA_complex ≥ 25 %
"""
from __future__ import annotations

import mdtraj as md
import numpy as np
import pandas as pd

from .traj import System

MAX_ASA = {  # Tien et al. 2013, theoretical, Å^2
    "ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167, "GLN": 225, "GLU": 223,
    "GLY": 104, "HIS": 224, "ILE": 197, "LEU": 201, "LYS": 236, "MET": 224, "PHE": 240,
    "PRO": 159, "SER": 155, "THR": 172, "TRP": 285, "TYR": 263, "VAL": 174,
}
LEVY_CLASSES = ["core", "rim", "support", "interior", "surface"]


def _res_sasa(t: md.Trajectory, probe_nm: float) -> np.ndarray:
    return 100.0 * md.shrake_rupley(t, probe_radius=probe_nm, n_sphere_points=240, mode="residue")


def sasa_levy(sysm: System, t: md.Trajectory, cfg):
    """Returns (per-frame BSA DataFrame, per-residue summary DataFrame)."""
    an = cfg["analysis"]
    stride = max(1, int(an["sasa_stride"]))
    tt = t[::stride]
    probe = an["sasa_probe_nm"]
    complex_sasa = _res_sasa(tt, probe)                      # F, R (Å^2)
    mono = np.zeros_like(complex_sasa)
    for atoms in (sysm.ab_atoms, sysm.ag_atoms):
        sub = tt.atom_slice(atoms)
        s = _res_sasa(sub, probe)
        res_ids = np.array([sysm.top.atom(a).residue.index for a in atoms])
        mono[:, np.unique(res_ids)] = s                      # atom_slice keeps residue order
    maxasa = np.array([MAX_ASA.get(r.name, 200.0) for r in sysm.top.residues])
    r_c = complex_sasa / maxasa
    r_m = mono / maxasa
    d_asa = mono - complex_sasa                              # buried on binding, Å^2
    iface = d_asa > 1.0
    cls = np.full(r_c.shape, "surface", dtype=object)
    cls[r_c < 0.25] = "interior"
    cls[iface & (r_c >= 0.25)] = "rim"
    cls[iface & (r_m >= 0.25) & (r_c < 0.25)] = "core"
    cls[iface & (r_m < 0.25)] = "support"

    ab_mask = np.isin(np.arange(sysm.top.n_residues), sysm.group_residues("antibody"))
    bsa = pd.DataFrame({
        "time_ns": tt.time / 1000.0,
        "bsa_total_A2": d_asa.sum(1),
        "bsa_antibody_A2": d_asa[:, ab_mask].sum(1),
        "bsa_antigen_A2": d_asa[:, ~ab_mask].sum(1),
    })
    rows = []
    for r in range(sysm.top.n_residues):
        c = cls[:, r]
        row = {"res_index": r, "dsasa_mean_A2": float(d_asa[:, r].mean()),
               "rasa_complex": float(r_c[:, r].mean()), "rasa_monomer": float(r_m[:, r].mean()),
               "interface_frac": float(iface[:, r].mean())}
        for k in LEVY_CLASSES:
            row[f"frac_{k}"] = float((c == k).mean())
        rows.append(row)
    res = pd.DataFrame(rows)
    res["levy_class"] = res[[f"frac_{k}" for k in LEVY_CLASSES]].idxmax(axis=1).str[5:]
    return bsa, res


def dssp_occupancy(sysm: System, t: md.Trajectory, residues: np.ndarray) -> pd.DataFrame:
    """Fraction of frames in helix (H), strand (E), coil (C) for the given residues."""
    ss = md.compute_dssp(t, simplified=True)
    rows = []
    for r in residues:
        col = ss[:, r]
        rows.append({"res_index": int(r), "ss_H": float((col == "H").mean()),
                     "ss_E": float((col == "E").mean()), "ss_C": float((col == "C").mean())})
    return pd.DataFrame(rows)
