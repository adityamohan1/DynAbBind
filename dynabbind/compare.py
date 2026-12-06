"""Variant comparison (e.g. wild type vs. point mutants, or several antibodies
against one antigen).

compare.yaml::

    outdir: comparison
    reference: WT                    # Δ values are variant − reference
    variants:                        # name -> project config (or its results directory)
      WT:    ../wt/config.yaml
      Y101A: ../Y101A/config.yaml
      W92A:  ../W92A/config.yaml

Residues are matched by position (chain, number, insertion code), so a mutated
position lines up with its wild-type counterpart.

Make variant projects from one wild-type config with::

    dynabbind variants -c wt/config.yaml -m B:Y101A -m A:W92A -m "B:D100A,B:Y101A"
"""
from __future__ import annotations

import copy
import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .config import Config, read_json, write_json
from .plots import style as S

log = logging.getLogger(__name__)



# ------------------------------------------------------------------------------
# variant generation
# ------------------------------------------------------------------------------
def make_variants(base_config: str, mutation_sets: list[str], root: str | None = None) -> list[Path]:
    base = Path(base_config).resolve()
    with open(base) as fh:
        raw = yaml.safe_load(fh) or {}
    root = Path(root) if root else base.parent / "variants"
    out = []
    names = {}
    for ms in mutation_sets:
        muts = [m.strip() for m in ms.split(",") if m.strip()]
        name = "_".join(m.split(":")[0] + m.split(":")[1] for m in muts)
        cfg = copy.deepcopy(raw)
        sysc = cfg.setdefault("system", {})
        sysc["mutations"] = list(sysc.get("mutations") or []) + muts
        inp = Path(sysc["input_pdb"])
        inp = inp if inp.is_absolute() else (base.parent / inp).resolve()
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        sysc["input_pdb"] = os.path.relpath(inp, d.resolve())     # portable: relative to the variant config
        cfg.setdefault("project", {})["name"] = f"{cfg.get('project', {}).get('name', 'complex')}_{name}"
        cfg["project"]["outdir"] = "results"
        with open(d / "config.yaml", "w") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)
        out.append(d / "config.yaml")
        names[name] = str((d / "config.yaml").relative_to(root))
    wt_out = (base.parent / (raw.get("project", {}).get("outdir", "results")))
    rel = lambda q: os.path.relpath(Path(q).resolve(), root.resolve())   # noqa: E731
    comp = {"outdir": "comparison", "reference": "WT",
            "variants": {"WT": rel(base), **{k: rel(root / v) for k, v in names.items()}}}
    with open(root / "compare.yaml", "w") as fh:
        yaml.safe_dump(comp, fh, sort_keys=False)
    log.info("Wrote %d variant configs and %s (WT results expected in %s)", len(out),
             root / "compare.yaml", wt_out)
    return out


# ------------------------------------------------------------------------------
# loading
# ------------------------------------------------------------------------------
def _project_dir(p: str, base: Path) -> tuple[Path, Config | None]:
    path = Path(p)
    path = path if path.is_absolute() else (base / path).resolve()
    if path.suffix in (".yaml", ".yml"):
        cfg = Config.load(path)
        return cfg.outdir, cfg
    return path, None


def _key(df: pd.DataFrame) -> pd.Series:
    return df.chain_id.astype(str) + ":" + df.resseq.astype(str) + df.icode.fillna("").astype(str)


def load_variants(spec: dict, base: Path) -> dict:
    out = {}
    for name, p in spec["variants"].items():
        d, cfg = _project_dir(p, base)
        t = d / "analysis" / "tables"
        res = pd.read_csv(t / "residues_hotspots.csv", keep_default_na=False, na_values=[""])
        res["icode"] = res["icode"].fillna("").astype(str)
        res["pos"] = _key(res)
        v = {"dir": d, "cfg": cfg, "res": res, "label": name,
             "summary": read_json(d / "analysis" / "summary.json")}
        muts = (cfg["system"].get("mutations") or []) if cfg is not None else []
        if muts and name != spec.get("reference"):
            v["label"] = " + ".join(muts)              # e.g. "B:Y101A", not the directory name
        for name_t in ("qc_timeseries", "mmgbsa_timeseries", "interactions_pairs_summary"):
            f = t / f"{name_t}.csv"
            v[name_t] = pd.read_csv(f, keep_default_na=False, na_values=[""]) if f.exists() else pd.DataFrame()
        out[name] = v
    return out


def relabel(V: dict) -> dict:
    """Key variants by their display label (mutation list); the reference keeps its name."""
    return {v["label"]: v for v in V.values()}


# ------------------------------------------------------------------------------
# tables
# ------------------------------------------------------------------------------
METRICS = ["hotspot_score", "contact_sum", "specific_occ", "e_total", "dsasa_mean_A2"]


def residue_matrix(V: dict, ref: str) -> pd.DataFrame:
    rows = []
    for name, v in V.items():
        r = v["res"]
        for m in METRICS:
            if m not in r:
                continue
            for pos, val, aa, grp in zip(r.pos, r[m], r.aa, r.group):
                rows.append({"variant": name, "pos": pos, "metric": m, "value": val, "aa": aa, "group": grp})
    df = pd.DataFrame(rows)
    refv = df[df.variant == ref].set_index(["pos", "metric"]).value
    df["delta"] = df.value - df.set_index(["pos", "metric"]).index.map(refv).to_numpy()
    return df


def mutated_positions(V: dict, ref: str) -> dict[str, set]:
    ra = V[ref]["res"].set_index("pos").aa
    out = {}
    for name, v in V.items():
        a = v["res"].set_index("pos").aa
        common = a.index.intersection(ra.index)
        out[name] = set(common[(a.loc[common] != ra.loc[common]).to_numpy()])
    return out


def global_table(V: dict) -> pd.DataFrame:
    rows = []
    for name, v in V.items():
        q = v["qc_timeseries"]
        per_rep = q.groupby("replica")[["dockq", "irmsd_A", "fnat", "bsa_total_A2"]].mean() if len(q) else pd.DataFrame()
        row = {"variant": name}
        for c in per_rep.columns:
            row[f"{c}_mean"] = per_rep[c].mean()
            row[f"{c}_sd"] = per_rep[c].std() if len(per_rep) > 1 else 0.0
        gb = v["mmgbsa_timeseries"]
        if len(gb):
            r = gb.groupby("replica").dG_mmgbsa_kcal.mean()
            row["dG_mmgbsa_mean"] = r.mean()
            row["dG_mmgbsa_sd"] = r.std() if len(r) > 1 else 0.0
        p = v["interactions_pairs_summary"]
        if len(p):
            spec = p[p.itype.isin(["fam_hb", "fam_sb", "fam_pi"]) & (p.freq_mean >= 0.5)]
            row["n_persistent_specific"] = len(spec)
        rows.append(row)
    return pd.DataFrame(rows)


def interaction_matrix(V: dict, ref: str | None = None) -> pd.DataFrame:
    """Occupancy of each specific residue-pair interaction family across variants
    (pairs matched by position)."""
    rows = []
    rr = V[ref or next(iter(V))]["res"]
    name_of = dict(zip(rr.pos, rr.chain_id.astype(str) + ":" + rr.aa + rr.resseq.astype(str) + rr.icode))
    for name, v in V.items():
        p = v["interactions_pairs_summary"]
        if p.empty:
            continue
        p = p[p.itype.isin(["fam_hb", "fam_sb", "fam_pi", "fam_hp"])].copy()
        pos = v["res"].set_index("res_index").pos
        aa = v["res"].set_index("res_index").aa
        p["pair"] = p.res_ab.map(pos) + " – " + p.res_ag.map(pos)
        p["family"] = p.itype.str[4:]
        p["label"] = p.res_ab.map(pos).map(name_of).fillna(p.res_ab.map(pos)) + " – " + \
            p.res_ag.map(pos).map(name_of).fillna(p.res_ag.map(pos))
        for r in p.itertuples():
            rows.append({"variant": name, "pair": r.pair, "label": r.label, "family": r.family,
                         "freq": r.freq_mean})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------
def _div_cmap():
    import matplotlib as mpl

    return mpl.colors.LinearSegmentedColormap.from_list("div", S.DIVERGING)


def fig_variant_heatmap(M: pd.DataFrame, muts: dict, ref: str, metric: str, label: str,
                        top_n: int = 30, symmetric=True):
    d = M[M.metric == metric]
    if d.empty:
        return None
    refd = M[(M.variant == ref) & (M.metric == "hotspot_score")].dropna(subset=["value"])
    keep = list(refd.nlargest(top_n, "value").pos)
    for s in muts.values():
        keep += [p for p in s if p not in keep]
    variants = [v for v in d.variant.unique() if v != ref]     # reference row is all zero
    if not variants:
        return None
    mat = d.pivot_table(index="variant", columns="pos", values="delta").reindex(index=variants, columns=keep)
    aa_ref = refd.set_index("pos").aa.reindex(keep).fillna("")
    fig, ax = plt.subplots(figsize=(min(S.DOUBLE, 1.2 + 0.16 * len(keep)), 0.9 + 0.22 * len(variants)),
                           constrained_layout=True)
    vmax = np.nanmax(np.abs(mat.to_numpy())) if symmetric else None
    vmax = vmax if vmax and np.isfinite(vmax) and vmax > 0 else 1.0
    im = ax.imshow(mat.to_numpy(), cmap=_div_cmap(), vmin=-vmax, vmax=vmax, aspect="auto",
                   interpolation="nearest")
    for i, v in enumerate(variants):
        for j, p in enumerate(keep):
            if p in muts.get(v, set()):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=S.INK, lw=1.0))
    ax.set_xticks(range(len(keep)), [f"{p.split(':')[0]}:{aa_ref[p]}{p.split(':')[1]}" for p in keep],
                  rotation=90, fontsize=S.FS_XS)
    ax.set_yticks(range(len(variants)), variants)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
    cb.set_label(f"Δ {label} vs {ref}", fontsize=S.FS_S)
    cb.outline.set_linewidth(0.4)
    ax.set_xlabel("Interface position (reference residue)  ·  boxed = mutated")
    return fig


def fig_globals(G: pd.DataFrame, ref: str):
    panels = [(c, l) for c, l in (("dG_mmgbsa", "ΔG MM/GBSA (kcal/mol)"), ("bsa_total_A2", "Buried SASA (Å²)"),
                                  ("dockq", "DockQ"), ("irmsd_A", "Interface RMSD (Å)"))
              if f"{c}_mean" in G]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(S.DOUBLE, 1.9), constrained_layout=True)
    axes = np.atleast_1d(axes)
    order = [ref] + [v for v in G.variant if v != ref]
    G = G.set_index("variant").loc[order].reset_index()
    y = np.arange(len(G))
    for ax, (c, lab), letter in zip(axes, panels, "abcd"):
        col = [S.NEUTRAL if v == ref else S.INK2 for v in G.variant]   # hue is reserved for families
        ax.barh(y, G[f"{c}_mean"], xerr=G[f"{c}_sd"], color=col, height=0.6,
                error_kw=dict(lw=0.6, capsize=0))
        ax.axvline(G.loc[G.variant == ref, f"{c}_mean"].iloc[0], color=S.INK, lw=0.5, ls=(0, (2, 2)))
        ax.set_yticks(y, G.variant if ax is axes[0] else [""] * len(G))
        ax.set_ylim(len(G) - 0.5, -0.5)
        ax.set_xlabel(lab)
        S.panel_label(ax, letter, x=-0.25 if ax is axes[0] else -0.08)
    return fig


def fig_interaction_fingerprint(I: pd.DataFrame, ref: str, top_n: int = 25):
    if I.empty:
        return None
    lab = I.drop_duplicates("pair").set_index("pair").label
    best = I.groupby(["pair", "family"]).freq.max().reset_index()
    best = best[best.freq >= 0.3].nlargest(top_n, "freq")
    if best.empty:
        return None
    variants = [ref] + [v for v in I.variant.unique() if v != ref]
    keys = list(zip(best.pair, best.family))
    mat = np.zeros((len(keys), len(variants)))
    look = I.set_index(["pair", "family", "variant"]).freq
    for i, (p, f) in enumerate(keys):
        for j, v in enumerate(variants):
            mat[i, j] = look.get((p, f, v), 0.0)
    fig, ax = plt.subplots(figsize=(2.4 + 0.32 * len(variants), 0.8 + 0.13 * len(keys)),
                           constrained_layout=True)
    for i, (p, f) in enumerate(keys):
        for j in range(len(variants)):
            v = mat[i, j]
            if v > 0.02:
                ax.scatter(j, i, s=6 + 60 * v, color=S.FAMILY_COLOR[f], lw=0)
    ax.set_xticks(range(len(variants)), variants, rotation=45, ha="right")
    dup = pd.Series([p for p, _ in keys]).duplicated(keep=False).to_numpy()
    short = {"sb": "salt bridge", "hb": "H-bond", "pi": "π", "hp": "hydrophobic"}
    ax.set_yticks(range(len(keys)), [lab.get(p, p) + (f"  ({short.get(f, f)})" if d else "")
                                     for (p, f), d in zip(keys, dup)], fontsize=S.FS_XS)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xlim(-0.6, len(variants) - 0.4)
    for yy in range(len(keys)):
        ax.axhline(yy, color=S.GRID, lw=0.4, zorder=0)
    for v in (0.25, 0.5, 1.0):
        ax.scatter([], [], s=6 + 60 * v, color=S.NEUTRAL, label=f"{int(100 * v)} %")
    fams = [f for f in S.FAMILY_NAME if f in {f for _, f in keys}]
    leg = ax.legend(title="Occupancy", loc="upper left", bbox_to_anchor=(1.0, 1.0), labelspacing=0.9)
    ax.add_artist(leg)
    ax.legend(handles=[plt.Line2D([], [], ls="", marker="o", ms=4, mfc=S.FAMILY_COLOR[f], mec="none",
                                  label=S.FAMILY_NAME[f]) for f in fams],
              title="Interaction", loc="lower left", bbox_to_anchor=(1.0, 0.0))
    return fig


def run_compare(compare_yaml: str) -> list[Path]:
    path = Path(compare_yaml).resolve()
    with open(path) as fh:
        spec = yaml.safe_load(fh)
    base = path.parent
    out = (base / spec.get("outdir", "comparison")).resolve()
    (out / "tables").mkdir(parents=True, exist_ok=True)
    ref = spec.get("reference") or next(iter(spec["variants"]))
    V = load_variants(spec, base)
    if ref not in V:
        raise ValueError(f"reference '{ref}' not among variants {list(V)}")
    V = relabel(V)
    fmt = spec.get("formats", ["pdf", "svg", "png"])
    S.apply(palette=spec.get("palette", "npg"))
    from .render import pm
    pm.use_palette(spec.get("palette", "npg"))
    M = residue_matrix(V, ref)
    muts = mutated_positions(V, ref)
    G = global_table(V)
    I = interaction_matrix(V, ref)
    M.to_csv(out / "tables" / "residue_metrics_by_variant.csv", index=False)
    G.to_csv(out / "tables" / "global_metrics_by_variant.csv", index=False)
    I.to_csv(out / "tables" / "interaction_occupancy_by_variant.csv", index=False)
    write_json({k: sorted(v) for k, v in muts.items()}, out / "tables" / "mutated_positions.json")
    made = []
    for name, fn in (
        ("figV1_delta_energy", lambda: fig_variant_heatmap(M, muts, ref, "e_total", "interaction energy (kcal/mol)")),
        ("figV2_delta_contacts", lambda: fig_variant_heatmap(M, muts, ref, "contact_sum", "contact sum")),
        ("figV3_delta_hotspot", lambda: fig_variant_heatmap(M, muts, ref, "hotspot_score", "hotspot score")),
        ("figV4_global_metrics", lambda: fig_globals(G, ref)),
        ("figV5_interaction_fingerprint", lambda: fig_interaction_fingerprint(I, ref)),
    ):
        try:
            fig = fn()
        except Exception:
            log.exception("%s failed", name)
            continue
        if fig is not None:
            made += S.save(fig, out / "figures", name, fmt, 600)
    # structural alignment of representatives on the reference
    try:
        from .render import scenes
        from .render.gallery import alignment_figure

        refv = V[ref]
        reps = [(n, v["dir"] / "analysis" / "representative.pdb") for n, v in V.items()
                if (v["dir"] / "analysis" / "representative.pdb").exists()]
        reps.sort(key=lambda t: t[0] != ref)
        ctx = scenes.Ctx(pdb=reps[0][1], residues=refv["res"], atoms=pd.DataFrame(),
                         outdir=out / "figures" / "structure")
        loop = spec.get("alignment_loop", "CDR-H3")
        rows = scenes.alignment(ctx, reps, loop)
        for r, (n, _) in zip(rows, reps):     # loop sequence per variant
            vr = V[n]["res"]
            r["seq"] = "".join(vr.loc[vr.region == loop, "aa"])
        made += alignment_figure(rows, loop, out / "figures", fmt, 600, name="figV6_alignment")
    except Exception:
        log.exception("variant alignment failed")
    log.info("Comparison written to %s", out)
    return made
