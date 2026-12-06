"""Residue–residue contact frequencies (after mdciao).

A contact between residues i (antibody) and j (antigen) exists in a frame when
their closest heavy-atom distance is <= ``contact_cutoff_A`` (mdciao default
4.5 Å, scheme "closest-heavy"). The frequency is the fraction of frames in
contact; a residue's *contact sum* (mdciao's per-residue "number of contacts")
is the sum of the frequencies of all its partner contacts.
"""
from __future__ import annotations

import mdtraj as md
import numpy as np
import pandas as pd

from .geometry import candidate_residue_pairs
from .traj import System


def heavy(top, atoms):
    s = set(np.asarray(atoms).tolist())
    return np.array([a.index for a in top.atoms if a.element.symbol != "H" and a.index in s])


def residue_contacts(sysm: System, trajs: dict, cfg):
    """Returns (pairs DataFrame [one row per (replica, pair)], dict replica->distance array)."""
    cut_nm = cfg["analysis"]["contact_cutoff_A"] / 10.0
    top = sysm.top
    pairs = candidate_residue_pairs(list(trajs.values()), top, heavy(top, sysm.ab_atoms),
                                    heavy(top, sysm.ag_atoms), cut_nm + 0.2)
    rows, dist = [], {}
    for rep, t in trajs.items():
        d, _ = md.compute_contacts(t, pairs, scheme="closest-heavy", periodic=False)
        dist[rep] = d.astype(np.float32)
        freq = (d <= cut_nm).mean(0)
        for (i, j), f, dm in zip(pairs, freq, d.mean(0)):
            rows.append({"replica": rep, "res_ab": int(i), "res_ag": int(j),
                         "freq": float(f), "mean_dist_A": float(10 * dm)})
    return pd.DataFrame(rows), pairs, dist


def summarize_pairs(df: pd.DataFrame, value: str = "freq") -> pd.DataFrame:
    g = df.groupby(["res_ab", "res_ag"])[value]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out = out.rename(columns={"mean": f"{value}_mean", "std": f"{value}_sd", "count": "n_rep"})
    out[f"{value}_sd"] = out[f"{value}_sd"].fillna(0.0)
    return out


def per_residue_contact_sum(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """Contact sums per residue and replica (antibody and antigen side)."""
    a = pairs_df.groupby(["replica", "res_ab"])["freq"].sum().reset_index()
    a.columns = ["replica", "res_index", "contact_sum"]
    b = pairs_df.groupby(["replica", "res_ag"])["freq"].sum().reset_index()
    b.columns = ["replica", "res_index", "contact_sum"]
    return pd.concat([a, b], ignore_index=True)


def control_set(freqs: pd.Series, frac: float = 0.9) -> pd.Index:
    """mdciao 'ctc_control': smallest set of contacts that accounts for ``frac`` of
    the total contact frequency (indices of the selected rows, most frequent first)."""
    s = freqs.sort_values(ascending=False)
    if s.sum() == 0:
        return s.index[:0]
    c = s.cumsum() / s.sum()
    n = int(np.searchsorted(c.to_numpy(), frac) + 1)
    return s.index[:n]
