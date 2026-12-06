"""Stage 3: run every analysis and write tidy tables to <outdir>/analysis/."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import contacts, energy, hotspots, interactions, qc, sasa
from .config import Config, write_json
from .traj import load_replicas, load_system

log = logging.getLogger(__name__)


def _label_pairs(df: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    lab = res.set_index("res_index")
    for side in ("ab", "ag"):
        col = f"res_{side}"
        df[f"label_{side}"] = df[col].map(lab["label"])
        df[f"region_{side}"] = df[col].map(lab["region"])
    return df


def _across_replicas(df: pd.DataFrame, keys: list[str], reps: list[str]) -> pd.DataFrame:
    """Mean/SD of 'freq' over replicas; a replica without the interaction counts as 0."""
    p = df.pivot_table(index=keys, columns="replica", values="freq", fill_value=0.0)
    p = p.reindex(columns=reps, fill_value=0.0)
    return pd.DataFrame({"freq_mean": p.mean(1), "freq_sd": p.std(1).fillna(0.0)}).reset_index()


def _medoid_frame(t, idx):
    import mdtraj as md

    t = t.slice(np.arange(t.n_frames), copy=True)
    t.superpose(t, 0, atom_indices=idx)
    mean = md.Trajectory(t.xyz.mean(0, keepdims=True), t.topology)
    return t[int(np.argmin(md.rmsd(t, mean, atom_indices=idx)))]


def _save_with_original_ids(frame, sysm, bfactors, out):
    frame.save_pdb(str(out), bfactors=bfactors)
    # restore original chain IDs / numbering / insertion codes (mdtraj renames them)
    res = sysm.residues.set_index("res_index")
    res_of = [a.residue.index for a in sysm.top.atoms]
    lines, k = [], 0
    for line in out.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            r = res.loc[res_of[k]]
            k += 1
            line = f"{line[:21]}{str(r.chain_id)[0]}{int(r.resseq):4d}{(r.icode or ' ')[0]}{line[27:]}"
        lines.append(line)
    out.write_text("\n".join(lines) + "\n")


def write_representative(sysm, trajs: dict, table: pd.DataFrame, cfg: Config) -> None:
    """Frame closest (interface backbone RMSD) to the mean interface structure, over
    all replicas and per replica; hotspot score in the B-factor column."""
    import mdtraj as md

    iface = set(table.loc[table.is_interface, "res_index"])
    idx = np.array([a.index for a in sysm.top.atoms
                    if a.residue.index in iface and a.name in ("N", "CA", "C", "O")])
    if not len(idx):
        idx = sysm.top.select("name CA")
    score = table.set_index("res_index")["hotspot_score"].fillna(0.0)
    bf = np.array([score.get(a.residue.index, 0.0) for a in sysm.top.atoms])
    allt = md.join(list(trajs.values()), check_topology=False)
    _save_with_original_ids(_medoid_frame(allt, idx), sysm, bf, cfg.path("analysis", "representative.pdb"))
    for rep, t in trajs.items():
        _save_with_original_ids(_medoid_frame(t, idx), sysm, bf,
                                cfg.path("analysis", f"representative_{rep}.pdb"))


def run_analysis(cfg: Config) -> dict:
    an = cfg["analysis"]
    T = lambda name: cfg.path("analysis", "tables", name)  # noqa: E731
    D = lambda name: cfg.path("analysis", "data", name)    # noqa: E731

    sysm = load_system(cfg)
    res = sysm.residues
    trajs = load_replicas(cfg, sysm)
    full = None
    if cfg["md"].get("full_system_interval_ps"):
        try:
            full = load_replicas(cfg, sysm, full_system=True) or None
        except Exception as exc:  # optional
            log.warning("Full-system frames unavailable, no water bridges: %s", exc)

    # ---- QC ------------------------------------------------------------------
    log.info("QC metrics")
    qcs, rmsfs = [], []
    for rep, t in trajs.items():
        q = qc.qc_timeseries(sysm, t, cfg)
        q.insert(0, "replica", rep)
        qcs.append(q)
        r = qc.rmsf(sysm, t)
        r.insert(0, "replica", rep)
        rmsfs.append(r)
    qc_df = pd.concat(qcs, ignore_index=True)
    rmsf_df = pd.concat(rmsfs, ignore_index=True)
    rmsf_df.merge(res[["res_index", "label", "region", "group"]], on="res_index") \
        .to_csv(T("rmsf.csv"), index=False)

    # ---- SASA / Levy ---------------------------------------------------------
    log.info("SASA and Levy classes")
    bsas, sasas = [], []
    for rep, t in trajs.items():
        b, s = sasa.sasa_levy(sysm, t, cfg)
        b.insert(0, "replica", rep)
        s.insert(0, "replica", rep)
        bsas.append(b)
        sasas.append(s)
    bsa_df = pd.concat(bsas, ignore_index=True)
    sasa_df = pd.concat(sasas, ignore_index=True)
    bsa_df.to_csv(T("bsa_timeseries.csv"), index=False)
    sasa_df.merge(res[["res_index", "label", "region", "group"]], on="res_index") \
        .to_csv(T("sasa_levy_residues.csv"), index=False)
    qc_df = pd.merge_asof(qc_df.sort_values("time_ns"), bsa_df.sort_values("time_ns"),
                          on="time_ns", by="replica", direction="nearest") \
        .sort_values(["replica", "time_ns"])
    qc_df.to_csv(T("qc_timeseries.csv"), index=False)

    # ---- contacts (mdciao) ----------------------------------------------------
    log.info("Residue contact frequencies")
    pairs_df, pairs, dist = contacts.residue_contacts(sysm, trajs, cfg)
    _label_pairs(pairs_df, res).to_csv(T("contacts_by_replica.csv"), index=False)
    csum = contacts.summarize_pairs(pairs_df)
    csum = _label_pairs(csum, res).sort_values("freq_mean", ascending=False)
    csum.to_csv(T("contacts_summary.csv"), index=False)
    for rep, d in dist.items():
        np.savez_compressed(D(f"contact_distances_{rep}.npz"), pairs=pairs, dist_nm=d,
                            time_ns=trajs[rep].time / 1000.0)
    contact_sums = contacts.per_residue_contact_sum(pairs_df)

    # ---- typed interactions (getcontacts) -------------------------------------
    log.info("Typed interactions")
    atom_df, res_masks = interactions.compute_interactions(sysm, trajs, cfg, full)
    if len(atom_df):
        atom_df = _label_pairs(atom_df, res)
        atom_df.to_csv(T("interactions_atoms_by_replica.csv"), index=False)
        asum = _across_replicas(atom_df, ["itype", "atom_ab", "atom_ag", "res_ab", "res_ag",
                                          "name_ab", "name_ag"], sorted(trajs))
        asum = _label_pairs(asum, res)
        asum.sort_values("freq_mean", ascending=False).to_csv(T("interactions_atoms_summary.csv"),
                                                              index=False)
    ptab = interactions.residue_pair_table(res_masks)
    ptab = _label_pairs(ptab, res)
    ptab.to_csv(T("interactions_pairs_by_replica.csv"), index=False)
    psum = _across_replicas(ptab, ["res_ab", "res_ag", "itype"], sorted(trajs))
    psum = _label_pairs(psum, res).sort_values("freq_mean", ascending=False)
    psum.to_csv(T("interactions_pairs_summary.csv"), index=False)
    dom = interactions.dominant_family(ptab) if len(ptab) else pd.DataFrame()
    if len(dom):
        _label_pairs(dom, res).to_csv(T("interactions_dominant.csv"), index=False)
    occ = interactions.residue_occupancy(res_masks)
    occ.to_csv(T("interactions_residue_occupancy.csv"), index=False)
    for rep, d in res_masks.items():
        np.savez_compressed(D(f"interaction_masks_{rep}.npz"),
                            time_ns=trajs[rep].time / 1000.0,
                            **{f"{k}_pairs": v[0] for k, v in d.items()},
                            **{f"{k}_mask": np.packbits(v[1], axis=0) for k, v in d.items()},
                            **{f"{k}_nframes": np.array(v[1].shape[0]) for k, v in d.items()})

    # ---- energies --------------------------------------------------------------
    log.info("Pairwise interaction energies")
    e_pairs = energy.pairwise_energy(sysm, trajs, cfg)
    e_res = energy.per_residue_energy(e_pairs)
    if len(e_pairs):
        _label_pairs(e_pairs, res).to_csv(T("energy_pairs_by_replica.csv"), index=False)
        e_res.to_csv(T("energy_residues_by_replica.csv"), index=False)
    gb = pd.DataFrame()
    if an.get("mmgbsa"):
        log.info("MM/GBSA")
        gb = energy.mmgbsa(sysm, trajs, cfg)
        if len(gb):
            gb.to_csv(T("mmgbsa_timeseries.csv"), index=False)

    # ---- secondary structure of interface -----------------------------------
    # ---- consensus residue table ----------------------------------------------
    log.info("Hotspot scoring")
    table = hotspots.build_residue_table(res, contact_sums, occ, sasa_df, e_res, rmsf_df, cfg)
    if an.get("dssp"):
        iface = table.loc[table.is_interface, "res_index"].to_numpy()
        ss = []
        for rep, t in trajs.items():
            s = sasa.dssp_occupancy(sysm, t, iface)
            s.insert(0, "replica", rep)
            ss.append(s)
        ss = pd.concat(ss).groupby("res_index")[["ss_H", "ss_E", "ss_C"]].mean()
        table = table.set_index("res_index").join(ss).reset_index()
    table.to_csv(T("residues_hotspots.csv"), index=False)
    regions = hotspots.region_contributions(table)
    regions.to_csv(T("antibody_region_contributions.csv"), index=False)
    write_representative(sysm, trajs, table, cfg)

    # ---- summary ----------------------------------------------------------------
    metrics = ["rmsd_complex_A", "rmsd_antibody_A", "rmsd_antigen_A", "irmsd_A", "lrmsd_A",
               "fnat", "fnonnat", "dockq", "rg_complex_A", "bsa_total_A2"]
    per_rep = qc_df.groupby("replica")[metrics].mean()
    summary = {
        "n_replicas": len(trajs),
        "frames_per_replica": {k: int(v.n_frames) for k, v in trajs.items()},
        "analysed_ns_per_replica": {k: float((v.time[-1] - v.time[0]) / 1000) for k, v in trajs.items()},
        "qc_mean_over_replicas": per_rep.mean().round(3).to_dict(),
        "qc_sd_over_replicas": per_rep.std().fillna(0).round(3).to_dict(),
        "n_interface_residues": {g: int(((table.group == g) & table.is_interface).sum())
                                 for g in ("antibody", "antigen")},
        "n_persistent_contacts": int((csum.freq_mean >= an["persistent_frac"]).sum()),
    }
    if len(gb):
        r = gb.groupby("replica").dG_mmgbsa_kcal.mean()
        summary["mmgbsa_dG_kcal_mean"] = round(float(r.mean()), 2)
        summary["mmgbsa_dG_kcal_sd_over_replicas"] = round(float(r.std()) if len(r) > 1 else 0.0, 2)
    top = table[table.is_interface].sort_values("hotspot_score", ascending=False)
    summary["top_antibody_residues"] = top[top.group == "antibody"].head(10)[
        ["label", "region", "hotspot_score"]].round(3).to_dict("records")
    summary["top_epitope_residues"] = top[top.group == "antigen"].head(10)[
        ["label", "hotspot_score"]].round(3).to_dict("records")
    write_json(summary, cfg.path("analysis", "summary.json"))
    log.info("Analysis complete: %s", cfg.path("analysis"))
    return summary
