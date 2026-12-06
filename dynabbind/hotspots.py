"""Consensus residue importance ("hotspot") score.

For every interface residue four independent descriptors are computed per
replica and averaged:

  contact_sum     Σ contact frequencies with partner residues   (mdciao)
  specific_occ    Σ occupancies of salt bridge + H-bond + π families (getcontacts)
  dsasa_mean      Å² buried on binding                          (DynaPIN/Levy)
  -e_total        favourable interaction energy, kcal/mol       (force field)

Each descriptor is converted to a percentile rank among interface residues of
the same side (antibody or antigen) and the score is their mean (0–1). Missing
descriptors (e.g. no energies) are dropped from the mean rather than imputed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DESCRIPTORS = ["contact_sum", "specific_occ", "dsasa_mean_A2", "neg_e_total"]


def _agg(df: pd.DataFrame, key: str, cols: list[str]) -> pd.DataFrame:
    g = df.groupby(key)[cols]
    m = g.mean()
    s = g.std().fillna(0.0)
    s.columns = [f"{c}_sd" for c in cols]
    return m.join(s)


def build_residue_table(residues: pd.DataFrame, contact_sums: pd.DataFrame,
                        occupancy: pd.DataFrame, sasa: pd.DataFrame,
                        energy: pd.DataFrame, rmsf: pd.DataFrame, cfg) -> pd.DataFrame:
    an = cfg["analysis"]
    out = residues.set_index("res_index").copy()
    out = out.join(_agg(contact_sums, "res_index", ["contact_sum"]))

    if len(occupancy):
        occ = occupancy.pivot_table(index=["replica", "res_index"], columns="family",
                                    values="occupancy", fill_value=0.0).reset_index()
        fams = [c for c in occ.columns if c not in ("replica", "res_index")]
        occ["specific_occ"] = occ[[f for f in ("sb", "hb", "pi") if f in fams]].sum(1) if any(
            f in fams for f in ("sb", "hb", "pi")) else 0.0
        occ = occ.rename(columns={f: f"occ_{f}" for f in fams})
        occ_cols = [f"occ_{f}" for f in fams] + ["specific_occ"]
        out = out.join(_agg(occ, "res_index", occ_cols))
    if len(sasa):
        sc = [c for c in sasa.columns if c not in ("replica", "res_index", "levy_class")]
        out = out.join(_agg(sasa, "res_index", sc))
        lc = sasa.groupby("res_index")[[c for c in sasa.columns if c.startswith("frac_")]].mean()
        out["levy_class"] = lc.idxmax(axis=1).str[5:]
    if len(energy):
        out = out.join(_agg(energy, "res_index", ["e_vdw", "e_elec", "e_total"]))
        out["neg_e_total"] = -out["e_total"]
    if len(rmsf):
        out = out.join(_agg(rmsf, "res_index", ["rmsf_A"]))

    for c in DESCRIPTORS + ["interface_frac"]:
        if c not in out:
            out[c] = np.nan
    out[["contact_sum", "specific_occ"]] = out[["contact_sum", "specific_occ"]].fillna(0.0)
    out["is_interface"] = (out["contact_sum"] >= an["min_freq"]) | (out["dsasa_mean_A2"].fillna(0) > 5.0)
    out["persistent"] = out["interface_frac"].fillna(0) >= an["persistent_frac"]

    out["hotspot_score"] = np.nan
    for grp in ("antibody", "antigen"):
        m = out.is_interface & (out.group == grp)
        if not m.any():
            continue
        ranks = []
        for c in DESCRIPTORS:
            col = out.loc[m, c]
            if col.notna().any():
                ranks.append(col.rank(pct=True, method="average"))
        out.loc[m, "hotspot_score"] = pd.concat(ranks, axis=1).mean(1)
    out["hotspot_rank"] = out.groupby("group")["hotspot_score"].rank(ascending=False, method="min")
    return out.reset_index()


def region_contributions(table: pd.DataFrame) -> pd.DataFrame:
    """Share of contacts, buried area and energy per antibody region (CDR-H3 etc.)."""
    ab = table[(table.group == "antibody") & table.is_interface].copy()
    if ab.empty:
        return pd.DataFrame()
    cols = {"contact_sum": "contact_sum", "dsasa_mean_A2": "dsasa_mean_A2"}
    if "e_total" in ab:
        cols["e_total"] = "e_total"
    g = ab.groupby("region").agg(n_residues=("res_index", "size"),
                                 **{k: (v, "sum") for k, v in cols.items()})
    for c in cols:
        tot = g[c].sum()
        g[f"{c}_pct"] = 100 * g[c] / tot if tot else np.nan
    return g.reset_index().sort_values("contact_sum", ascending=False)
