"""Publication figures built from the analysis tables.

Every ``draw_*`` function draws onto axes it is given, so the same code makes
the stand-alone panels and the composite summary figure.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch
from matplotlib.path import Path as MPath

from ..interactions import FAMILY, FAMILY_ORDER
from . import style as S

log = logging.getLogger(__name__)
SPECIFIC = ["sb", "hb", "pi", "hp", "wb"]
REGION_ORDER = ["FR-H1", "CDR-H1", "FR-H2", "CDR-H2", "FR-H3", "CDR-H3", "FR-H4",
                "FR-L1", "CDR-L1", "FR-L2", "CDR-L2", "FR-L3", "CDR-L3", "FR-L4", "Const", "H", "L", "S"]


# ------------------------------------------------------------------------------
# data access
# ------------------------------------------------------------------------------
class Results:
    def __init__(self, outdir: Path, cfg):
        self.cfg = cfg
        self.dir = Path(outdir) / "analysis"
        self.tdir = self.dir / "tables"
        self.ddir = self.dir / "data"
        self._cache = {}

    def t(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            p = self.tdir / f"{name}.csv"
            df = pd.read_csv(p, keep_default_na=False, na_values=[""]) if p.exists() \
                else pd.DataFrame()
            for c in ("icode", "region", "region_ab", "region_ag", "scheme_number"):
                if c in df:
                    df[c] = df[c].fillna("").astype(str)
            self._cache[name] = df
        return self._cache[name]

    @property
    def residues(self):
        return self.t("residues_hotspots")

    def replicas(self):
        q = self.t("qc_timeseries")
        return sorted(q.replica.unique()) if len(q) else []

    def masks(self, rep: str) -> tuple[np.ndarray, dict]:
        z = np.load(self.ddir / f"interaction_masks_{rep}.npz")
        out = {}
        for k in z.files:
            if k.endswith("_pairs"):
                it = k[:-6]
                n = int(z[f"{it}_nframes"])
                out[it] = (z[k], np.unpackbits(z[f"{it}_mask"], axis=0, count=n).astype(bool))
        return z["time_ns"], out

    def contact_distances(self, rep: str):
        z = np.load(self.ddir / f"contact_distances_{rep}.npz")
        return z["pairs"], z["dist_nm"], z["time_ns"]


def _rep_colors(reps):
    return S.replica_colors(reps)


def _many(reps) -> bool:
    """Too many replicas to tell apart: draw them thin grey plus a bold mean."""
    return len(reps) > len(S.REPLICA_COLORS)


def _region_sort_key(region: str) -> int:
    return REGION_ORDER.index(region) if region in REGION_ORDER else len(REGION_ORDER)


def _res_label(row, with_region=True) -> str:
    reg = row.get("region", "")
    if with_region and isinstance(reg, str) and reg and reg not in ("Ag",):
        return f"{row['label']} · {reg}"
    return row["label"]


# ------------------------------------------------------------------------------
# QC
# ------------------------------------------------------------------------------
QC_PANELS = [
    ("rmsd_complex_A", "Backbone RMSD (Å)"),
    ("irmsd_A", "Interface RMSD (Å)"),
    ("lrmsd_A", "Ligand RMSD (Å)"),
    ("fnat", "Fnat"),
    ("dockq", "DockQ"),
    ("bsa_total_A2", "Buried SASA (Å²)"),
]


def draw_timeseries(ax, q: pd.DataFrame, col: str, ylabel: str, reps, colors, smooth: int = 5):
    for r in reps:
        d = q[q.replica == r].sort_values("time_ns")
        if col not in d or d[col].isna().all():
            continue
        y = d[col].to_numpy(float)
        ax.plot(d.time_ns, y, color=colors[r], lw=0.4, alpha=0.25)
        if len(y) >= smooth:
            ys = pd.Series(y).rolling(smooth, center=True, min_periods=1).mean()
            ax.plot(d.time_ns, ys, color=colors[r], lw=1.2, label=r)
    if _many(reps):
        piv = q.pivot_table(index="time_ns", columns="replica", values=col)
        ax.plot(piv.index, piv.mean(1).rolling(smooth, center=True, min_periods=1).mean(),
                color=S.INK, lw=1.4, label="mean")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Time (ns)")
    if col in ("fnat", "dockq"):
        ax.set_ylim(0, 1.02)
    if col == "dockq":
        for v, lab in ((0.23, "acceptable"), (0.49, "medium"), (0.80, "high")):
            ax.axhline(v, color=S.GRID, lw=0.6, zorder=0)
            ax.text(1.0, v, f" {lab}", transform=ax.get_yaxis_transform(), va="center",
                    ha="left", fontsize=S.FS_XS, color=S.INK2, clip_on=False)


def fig_qc(R: Results):
    q = R.t("qc_timeseries")
    reps = R.replicas()
    colors = _rep_colors(reps)
    fig, axes = plt.subplots(2, 3, figsize=(S.DOUBLE, S.DOUBLE * 0.48), constrained_layout=True)
    for ax, (col, lab), letter in zip(axes.flat, QC_PANELS, "abcdef"):
        draw_timeseries(ax, q, col, lab, reps, colors)
        S.panel_label(ax, letter, x=-0.22)
    handles = [Line2D([], [], color=colors[r], lw=1.2, label=r) for r in reps]
    if _many(reps):
        handles = [Line2D([], [], color=S.NEUTRAL, lw=0.8, label="replicas"),
                   Line2D([], [], color=S.INK, lw=1.4, label="mean")]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    return fig


def fig_mmgbsa(R: Results):
    gb = R.t("mmgbsa_timeseries")
    if gb.empty:
        return None
    reps = sorted(gb.replica.unique())
    colors = _rep_colors(reps)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(S.ONE_HALF, S.SINGLE * 0.5),
                                 gridspec_kw={"width_ratios": [3, 1]}, constrained_layout=True)
    draw_timeseries(a1, gb, "dG_mmgbsa_kcal", "ΔG$_{MM/GBSA}$ (kcal/mol)", reps, colors, smooth=3)
    means = gb.groupby("replica").dG_mmgbsa_kcal.mean()
    for i, r in enumerate(reps):
        v = gb[gb.replica == r].dG_mmgbsa_kcal
        a2.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(v)), v,
                   s=4, color=colors[r], alpha=0.5, lw=0)
        a2.plot([i - 0.25, i + 0.25], [means[r]] * 2, color=S.INK, lw=1.2)
    a2.set_xticks(range(len(reps)), reps, rotation=45, ha="right")
    a2.set_ylabel("ΔG (kcal/mol)")
    a2.set_title(f"{means.mean():.1f} ± {means.std() if len(means) > 1 else 0:.1f}".replace("-", "\u2212"),
                 fontsize=S.FS_M, fontweight="normal")
    S.panel_label(a1, "a", x=-0.12)
    S.panel_label(a2, "b", x=-0.5)
    return fig


# ------------------------------------------------------------------------------
# RMSF with CDR shading
# ------------------------------------------------------------------------------
def fig_rmsf(R: Results):
    res = R.residues
    rm = R.t("rmsf")
    if rm.empty:
        return None
    reps = sorted(rm.replica.unique())
    chains = list(dict.fromkeys(res.chain_id))
    fig, axes = plt.subplots(len(chains), 1, figsize=(S.DOUBLE, 1.15 * len(chains) + 0.4),
                             constrained_layout=True, squeeze=False)
    for ax, ch, letter in zip(axes[:, 0], chains, "abcdefgh"):
        rc = res[res.chain_id == ch].sort_values("res_index")
        x = np.arange(len(rc))
        pos = dict(zip(rc.res_index, x))
        # CDR bands
        for reg, grp in rc.groupby("region"):
            if not str(reg).startswith("CDR"):
                continue
            xs = grp.res_index.map(pos)
            ax.axvspan(xs.min() - 0.5, xs.max() + 0.5, color=S.CDR_SHADE, zorder=0, lw=0)
            ax.text((xs.min() + xs.max()) / 2, 1.0, reg, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=S.FS_XS, color=S.INK2)
        for r in reps:
            d = rm[(rm.replica == r) & rm.res_index.isin(rc.res_index)].sort_values("res_index")
            ax.plot(d.res_index.map(pos), d.rmsf_A, color=S.NEUTRAL if len(reps) > 1 else S.INK,
                    lw=0.6)
        if len(reps) > 1:
            m = rm[rm.res_index.isin(rc.res_index)].groupby("res_index").rmsf_A.mean()
            ax.plot(m.index.map(pos), m.values, color=S.INK, lw=1.0)
        iface = rc[rc.is_interface.astype(bool)]
        ax.plot(iface.res_index.map(pos), np.zeros(len(iface)), "|", color=S.INK, ms=4,
                mew=0.8, transform=ax.get_xaxis_transform(), clip_on=False)
        step = max(1, len(rc) // 20)
        ax.set_xticks(x[::step], [f"{a}{n}" for a, n in zip(rc.aa, rc.resseq)][::step],
                      rotation=90, fontsize=S.FS_XS)
        ax.set_xlim(-1, len(rc))
        ax.set_ylim(bottom=0)
        role = rc.role.iloc[0]
        ax.set_ylabel("RMSF (Å)")
        ax.text(0.0, 1.0, f"Chain {ch} · {'antigen' if role == 'antigen' else role + ' chain'}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=S.FS_M)
        S.panel_label(ax, letter, x=-0.065, y=1.0)
    handles = [Line2D([], [], color=S.INK, lw=1.0, label="mean" if len(reps) > 1 else reps[0]),
               Line2D([], [], color="none", marker="|", mec=S.INK, ms=5, label="interface residue"),
               Patch(color=S.CDR_SHADE, label="CDR")]
    if len(reps) > 1:
        handles.insert(1, Line2D([], [], color=S.NEUTRAL, lw=0.6, label=f"replicas (n = {len(reps)})"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    return fig


# ------------------------------------------------------------------------------
# contact map
# ------------------------------------------------------------------------------
def _interface_residues(R: Results, group: str, n: int | None = None) -> pd.DataFrame:
    res = R.residues
    d = res[(res.group == group) & (res.contact_sum >= R.cfg["analysis"]["min_freq"])]
    if group == "antibody":
        d = d.assign(_k=d.region.map(_region_sort_key)).sort_values(["chain_index", "res_index"])
    else:
        d = d.sort_values("res_index")
    if n:
        keep = d.nlargest(n, "contact_sum").res_index
        d = d[d.res_index.isin(keep)]
    return d


def draw_contact_map(ax, R: Results, cax=None, max_res: int = 40):
    cs = R.t("contacts_summary")
    dom = R.t("interactions_dominant")
    ab = _interface_residues(R, "antibody", max_res)
    ag = _interface_residues(R, "antigen", max_res)
    M = np.zeros((len(ab), len(ag)))
    ri = {r: i for i, r in enumerate(ab.res_index)}
    ci = {r: i for i, r in enumerate(ag.res_index)}
    for _, row in cs.iterrows():
        if row.res_ab in ri and row.res_ag in ci:
            M[ri[row.res_ab], ci[row.res_ag]] = row.freq_mean
    im = ax.imshow(np.ma.masked_less(M, 0.01), cmap=S.SEQ_CMAP, vmin=0, vmax=1, aspect="auto",
                   interpolation="nearest")
    ax.set_facecolor("white")
    # specific-interaction markers
    if len(dom):
        for _, row in dom.iterrows():
            if row.res_ab in ri and row.res_ag in ci and row.dominant in ("sb", "hb", "pi") \
                    and row.dominant_freq >= 0.25:
                ax.plot(ci[row.res_ag], ri[row.res_ab], "o", ms=2.2, mfc=S.FAMILY_COLOR[row.dominant],
                        mec="white", mew=0.4)
    ax.set_yticks(range(len(ab)), [f"{l}" for l in ab.label], fontsize=S.FS_XS)
    ax.set_xticks(range(len(ag)), list(ag.label), rotation=90, fontsize=S.FS_XS)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)
    ax.tick_params(length=1.5)
    # region brackets to the right
    regs = ab.region.to_numpy()
    start = 0
    for i in range(1, len(regs) + 1):
        if i == len(regs) or regs[i] != regs[start]:
            ax.annotate("", xy=(len(ag) - 0.3, start - 0.4), xytext=(len(ag) - 0.3, i - 0.6),
                        xycoords="data", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", lw=0.6, color=S.INK2))
            ax.text(len(ag) + 0.1, (start + i - 1) / 2, regs[start], va="center", ha="left",
                    fontsize=S.FS_XS, color=S.INK2, clip_on=False)
            start = i
    ax.set_ylabel("Paratope residue")
    ax.set_xlabel("Epitope residue")
    if cax is not None:
        cb = plt.colorbar(im, cax=cax)
        cb.set_label("Contact frequency")
        cb.outline.set_linewidth(0.4)
    return im


def fig_contact_map(R: Results):
    ab = _interface_residues(R, "antibody", 40)
    ag = _interface_residues(R, "antigen", 40)
    w = min(S.DOUBLE, 1.4 + 0.11 * len(ag))
    h = 1.2 + 0.11 * len(ab)
    fig = plt.figure(figsize=(w + 0.9, h), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.03])
    ax = fig.add_subplot(gs[0])
    cax = fig.add_subplot(gs[1])
    draw_contact_map(ax, R, cax)
    handles = [Line2D([], [], ls="", marker="o", ms=4, mfc=S.FAMILY_COLOR[f], mec="white",
                      label=S.FAMILY_NAME[f]) for f in ("sb", "hb", "pi")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3,
              title="Dominant specific interaction (≥ 25 %)")
    return fig


# ------------------------------------------------------------------------------
# flare plot (mdciao-style chord diagram)
# ------------------------------------------------------------------------------
def draw_flare(ax, R: Results, min_freq: float = 0.2, label_top: int = 30):
    res = R.residues
    cs = R.t("contacts_summary")
    dom = R.t("interactions_dominant")
    cs = cs[cs.freq_mean >= min_freq]
    if cs.empty:
        ax.text(0.5, 0.5, "no contacts", ha="center")
        return
    nodes = sorted(set(cs.res_ab) | set(cs.res_ag))
    nd = res.set_index("res_index").loc[nodes].reset_index().sort_values(["chain_index", "res_index"])
    chains = list(dict.fromkeys(nd.chain_id))
    gap = 0.06 * 2 * np.pi / max(1, len(chains))
    span = 2 * np.pi - gap * len(chains)
    step = span / max(1, len(nd))
    theta, ang = {}, np.pi / 2
    chain_arcs = []
    for ch in chains:
        sub = nd[nd.chain_id == ch]
        a0 = ang
        for r in sub.res_index:
            theta[r] = ang - step / 2
            ang -= step
        chain_arcs.append((ch, sub.role.iloc[0], a0, ang))
        ang -= gap
    # chain arcs
    for ch, role, a0, a1 in chain_arcs:
        t = np.linspace(a0, a1, 50)
        ax.plot(1.06 * np.cos(t), 1.06 * np.sin(t), lw=3, color=S.GROUP_COLOR.get(role, S.NEUTRAL),
                solid_capstyle="butt")
        tm = (a0 + a1) / 2
        ax.text(1.58 * np.cos(tm), 1.58 * np.sin(tm),
                f"{'Antigen' if role == 'antigen' else role.capitalize()} ({ch})",
                ha="center", va="center", fontsize=S.FS_M, fontweight="bold")
    # CDR ticks
    for _, row in nd.iterrows():
        if str(row.region).startswith("CDR"):
            t = theta[row.res_index]
            ax.plot([1.0 * np.cos(t), 1.03 * np.cos(t)], [1.0 * np.sin(t), 1.03 * np.sin(t)],
                    color=S.INK2, lw=0.6)
    # edges
    fam = {(r.res_ab, r.res_ag): r.dominant for r in dom.itertuples()} if len(dom) else {}
    for r in cs.sort_values("freq_mean").itertuples():
        t1, t2 = theta[r.res_ab], theta[r.res_ag]
        p1 = np.array([np.cos(t1), np.sin(t1)]) * 0.98
        p2 = np.array([np.cos(t2), np.sin(t2)]) * 0.98
        ctrl = (p1 + p2) * 0.15
        path = MPath([p1, ctrl, p2], [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3])
        f = fam.get((r.res_ab, r.res_ag), "vdw")
        bg = f == "vdw"   # non-specific contacts recede behind specific ones
        ax.add_patch(PathPatch(path, fc="none", ec=S.FAMILY_COLOR[f],
                               lw=(0.3 + 1.2 * r.freq_mean) if bg else (0.4 + 2.2 * r.freq_mean),
                               alpha=(0.15 + 0.3 * r.freq_mean) if bg else (0.45 + 0.5 * r.freq_mean),
                               capstyle="round", zorder=1 if bg else 2))
    # nodes + labels
    summed = res.set_index("res_index").contact_sum
    lab_set = set(summed.loc[nodes].nlargest(label_top).index)
    for _, row in nd.iterrows():
        t = theta[row.res_index]
        ax.plot(np.cos(t) * 0.98, np.sin(t) * 0.98, "o", ms=1.8, color=S.INK, mew=0)
        if row.res_index in lab_set:
            deg = np.degrees(t) % 360
            flip = 90 < deg < 270
            ax.text(np.cos(t) * 1.11, np.sin(t) * 1.11, row.label.split(":")[1],
                    rotation=deg + 180 if flip else deg, rotation_mode="anchor",
                    ha="right" if flip else "left", va="center", fontsize=S.FS_XS)
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.75, 1.75)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_flare(R: Results):
    fig, ax = plt.subplots(figsize=(S.SINGLE * 1.25, S.SINGLE * 1.25), constrained_layout=True)
    draw_flare(ax, R)
    handles = [Line2D([], [], color=S.FAMILY_COLOR[f], lw=2, label=S.FAMILY_NAME[f])
               for f in FAMILY_ORDER]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3,
              title="Dominant interaction (edge width scales with contact frequency)")
    return fig


# ------------------------------------------------------------------------------
# interaction fingerprint / barcode over time (DynaPIN-style)
# ------------------------------------------------------------------------------
def _top_specific_pairs(R: Results, n: int) -> pd.DataFrame:
    p = R.t("interactions_pairs_summary")
    if p.empty:
        return p
    p = p[p.itype.str.startswith("fam_")].copy()
    p["family"] = p.itype.str[4:]
    p = p[p.family.isin(SPECIFIC)]
    p["prio"] = p.family.map({f: i for i, f in enumerate(FAMILY_ORDER)})
    # one row per residue pair: its most specific family with freq >= 0.1, else max
    rows = []
    for (a, b), g in p.groupby(["res_ab", "res_ag"]):
        g2 = g[g.freq_mean >= 0.1].sort_values("prio")
        best = g2.iloc[0] if len(g2) else g.sort_values("freq_mean").iloc[-1]
        rows.append(best)
    p = pd.DataFrame(rows)
    return p.sort_values("freq_mean", ascending=False).head(n)


def fig_fingerprint(R: Results, n: int = 20):
    top = _top_specific_pairs(R, n)
    if top.empty:
        return None
    reps = R.replicas()
    fig = plt.figure(figsize=(S.DOUBLE, 0.9 + 0.14 * len(top)), constrained_layout=True)
    gs = fig.add_gridspec(1, len(reps) + 1, width_ratios=[4] * len(reps) + [1.3])
    axes = [fig.add_subplot(gs[i]) for i in range(len(reps))]
    axb = fig.add_subplot(gs[-1])
    for k, (ax, rep) in enumerate(zip(axes, reps)):
        time, masks = R.masks(rep)
        for y, row in enumerate(top.itertuples()):
            col = np.zeros(len(time), bool)
            for it, (pairs, m) in masks.items():
                if FAMILY[it] != row.family or not len(pairs):
                    continue
                hit = np.where((pairs[:, 0] == row.res_ab) & (pairs[:, 1] == row.res_ag))[0]
                if len(hit):
                    col |= m[:, hit[0]]
            # draw runs as rectangles
            on = np.flatnonzero(np.diff(np.r_[0, col.astype(int), 0]))
            dt = np.median(np.diff(time)) if len(time) > 1 else 1
            for s, e in zip(on[::2], on[1::2]):
                ax.barh(y, time[e - 1] - time[s] + dt, left=time[s] - dt / 2, height=0.72,
                        color=S.FAMILY_COLOR[row.family], lw=0)
        ax.set_ylim(len(top) - 0.5, -0.5)
        ax.set_xlim(time[0], time[-1])
        ax.set_xlabel("Time (ns)")
        ax.set_title(rep, fontsize=S.FS_M, fontweight="normal")
        if k == 0:
            ax.set_yticks(range(len(top)),
                          [f"{a} – {b}" for a, b in zip(top.label_ab, top.label_ag)], fontsize=S.FS_XS)
        else:
            ax.set_yticks([])
        ax.spines["left"].set_visible(k == 0)
    y = np.arange(len(top))
    axb.barh(y, top.freq_mean * 100, xerr=top.freq_sd * 100, height=0.6,
             color=[S.FAMILY_COLOR[f] for f in top.family], error_kw=dict(lw=0.5, capsize=0))
    axb.set_ylim(len(top) - 0.5, -0.5)
    axb.set_yticks([])
    axb.spines["left"].set_visible(False)
    axb.set_xlim(0, 105)
    axb.set_xlabel("Occupancy (%)")
    handles = [Patch(color=S.FAMILY_COLOR[f], label=S.FAMILY_NAME[f])
               for f in SPECIFIC if f in set(top.family)]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    return fig


# ------------------------------------------------------------------------------
# hotspot ranking (bar + family dot matrix)
# ------------------------------------------------------------------------------
def draw_hotspots(ax_bar, ax_dot, R: Results, group: str, n: int = 15, show_legend=True):
    res = R.residues
    d = res[(res.group == group) & res.is_interface.astype(bool)].nlargest(n, "hotspot_score")
    y = np.arange(len(d))
    ax_bar.barh(y, d.hotspot_score, height=0.62, color=S.GROUP_COLOR["heavy" if group == "antibody" else "antigen"])
    ax_bar.set_ylim(len(d) - 0.5, -0.5)
    labels = [_res_label(r, group == "antibody") for _, r in d.iterrows()]
    ax_bar.set_yticks(y, labels, fontsize=S.FS_XS)
    ax_bar.set_xlim(0, 1)
    ax_bar.set_xlabel("Consensus score")
    ax_bar.set_title("Paratope" if group == "antibody" else "Epitope", loc="left")
    fams = [f for f in SPECIFIC if f"occ_{f}" in d]
    for j, f in enumerate(fams):
        v = d[f"occ_{f}"].fillna(0).to_numpy()
        ax_dot.scatter(np.full(len(d), j)[v > 0.02], y[v > 0.02], s=4 + 40 * v[v > 0.02],
                       color=S.FAMILY_COLOR[f], lw=0)
    ax_dot.set_xlim(-0.6, len(fams) - 0.4)
    ax_dot.set_ylim(len(d) - 0.5, -0.5)
    ax_dot.set_xticks(range(len(fams)), [S.FAMILY_NAME[f] for f in fams], rotation=60, ha="right",
                      fontsize=S.FS_XS)
    ax_dot.set_yticks([])
    ax_dot.spines["left"].set_visible(False)
    for yy in y:
        ax_dot.axhline(yy, color=S.GRID, lw=0.4, zorder=0)
    if show_legend:
        for v in (0.25, 0.5, 1.0):
            ax_dot.scatter([], [], s=4 + 40 * v, color=S.NEUTRAL, label=f"{int(v * 100)} %")
        ax_dot.legend(title="Occupancy", loc="upper left", bbox_to_anchor=(1.0, 1.0), labelspacing=0.8)


def fig_hotspots(R: Results, n: int = 15):
    fig = plt.figure(figsize=(S.DOUBLE, 0.9 + 0.13 * n), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.6, 1.0, 1.6, 1.0])
    for k, grp in enumerate(("antibody", "antigen")):
        a, b = fig.add_subplot(gs[2 * k]), fig.add_subplot(gs[2 * k + 1])
        draw_hotspots(a, b, R, grp, n, show_legend=(k == 1))
        S.panel_label(a, "ab"[k], x=-0.55)
    return fig


# ------------------------------------------------------------------------------
# energy decomposition
# ------------------------------------------------------------------------------
def fig_energy(R: Results, n: int = 15):
    res = R.residues
    if "e_total" not in res or res.e_total.isna().all():
        return None
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE, 0.8 + 0.14 * n), constrained_layout=True)
    for ax, grp, letter in zip(axes, ("antibody", "antigen"), "ab"):
        d = res[res.group == grp].nsmallest(n, "e_total")
        y = np.arange(len(d))
        ax.barh(y - 0.18, d.e_vdw, height=0.34, color=S.ENERGY_COLOR["vdw"], label="van der Waals")
        ax.barh(y + 0.18, d.e_elec, height=0.34, color=S.ENERGY_COLOR["elec"],
                label="Electrostatic (ε = 4r)")
        ax.errorbar(d.e_total, y, xerr=d.get("e_total_sd"), fmt="o", ms=3.2, mfc=S.ENERGY_COLOR["total"],
                    mec="white", mew=0.5, color=S.ENERGY_COLOR["total"], lw=0.6, capsize=0,
                    label="Total ± SD", zorder=3)
        ax.axvline(0, color=S.INK, lw=0.5)
        ax.set_yticks(y, [_res_label(r, grp == "antibody") for _, r in d.iterrows()], fontsize=S.FS_XS)
        ax.set_ylim(len(d) - 0.5, -0.5)
        ax.set_xlabel("Interaction energy (kcal/mol)")
        ax.set_title("Paratope" if grp == "antibody" else "Epitope", loc="left")
        S.panel_label(ax, letter, x=-0.42)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3)
    return fig


# ------------------------------------------------------------------------------
# Levy classes
# ------------------------------------------------------------------------------
def fig_levy(R: Results, n: int = 25):
    res = R.residues
    if "frac_core" not in res:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE, 0.8 + 0.12 * n), constrained_layout=True)
    classes = ["core", "support", "rim", "interior", "surface"]
    for ax, grp, letter in zip(axes, ("antibody", "antigen"), "ab"):
        d = res[(res.group == grp) & (res.interface_frac > 0)].nlargest(n, "dsasa_mean_A2")
        y = np.arange(len(d))
        left = np.zeros(len(d))
        for c in classes:
            v = d[f"frac_{c}"].fillna(0).to_numpy()
            ax.barh(y, v, left=left, height=0.7, color=S.LEVY_COLOR[c], label=c.capitalize(),
                    edgecolor="white", linewidth=0.5)
            left += v
        ax.set_yticks(y, [_res_label(r, grp == "antibody") for _, r in d.iterrows()], fontsize=S.FS_XS)
        ax.set_ylim(len(d) - 0.5, -0.5)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Fraction of frames")
        ax.axvline(R.cfg["analysis"]["persistent_frac"], color=S.INK, lw=0.5, ls=(0, (2, 2)))
        ax.set_title("Paratope" if grp == "antibody" else "Epitope", loc="left")
        S.panel_label(ax, letter, x=-0.42)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=5)
    return fig


# ------------------------------------------------------------------------------
# antibody region (CDR) contributions
# ------------------------------------------------------------------------------
def draw_regions(axes, R: Results):
    reg = R.t("antibody_region_contributions")
    if reg.empty:
        return
    reg = reg.assign(_k=reg.region.map(_region_sort_key)).sort_values("_k")
    metrics = [("contact_sum_pct", "Contacts (%)"), ("dsasa_mean_A2_pct", "Buried area (%)")]
    if "e_total_pct" in reg:
        metrics.append(("e_total_pct", "Interaction energy (%)"))
    y = np.arange(len(reg))
    for ax, (col, lab) in zip(axes, metrics):
        colors = [S.REGION_COLOR["cdr"] if str(r).startswith("CDR") else S.REGION_COLOR["fr"]
                  for r in reg.region]
        ax.barh(y, reg[col], height=0.65, color=colors)
        for yy, v in zip(y, reg[col]):
            ax.text(v + 1, yy, f"{v:.0f}", va="center", fontsize=S.FS_XS, color=S.INK2)
        ax.set_ylim(len(reg) - 0.5, -0.5)
        ax.set_xlabel(lab)
        ax.set_xlim(0, max(10, reg[col].max() * 1.2))
    axes[0].set_yticks(y, reg.region)


def fig_regions(R: Results):
    reg = R.t("antibody_region_contributions")
    fig, axes = plt.subplots(1, 3, figsize=(S.DOUBLE, 0.7 + 0.17 * max(4, len(reg))),
                             constrained_layout=True, sharey=True)
    draw_regions(axes, R)
    for ax, letter in zip(axes, "abc"):
        S.panel_label(ax, letter, x=-0.12 if letter != "a" else -0.3)
    return fig


# ------------------------------------------------------------------------------
# bipartite interaction network
# ------------------------------------------------------------------------------
def fig_network(R: Results, min_freq: float = 0.25):
    dom = R.t("interactions_dominant")
    res = R.residues.set_index("res_index")
    if dom.empty:
        return None
    e = dom[(dom.dominant != "vdw") & (dom.dominant_freq >= min_freq)]
    if e.empty:
        return None
    ab = res.loc[sorted(set(e.res_ab))].reset_index()
    ab = ab.assign(_k=ab.region.map(_region_sort_key)).sort_values(["chain_index", "_k", "res_index"])
    ag = res.loc[sorted(set(e.res_ag))].reset_index()
    n = max(len(ab), len(ag))
    fig, ax = plt.subplots(figsize=(S.SINGLE * 1.3, 0.6 + 0.16 * n), constrained_layout=True)
    ya = dict(zip(ab.res_index, np.linspace(0, n - 1, len(ab)) if len(ab) > 1 else [n / 2]))
    yg = dict(zip(ag.res_index, np.linspace(0, n - 1, len(ag)) if len(ag) > 1 else [n / 2]))
    xa, xg = 0.0, 1.0
    for r in e.sort_values("dominant_freq").itertuples():
        y1, y2 = ya[r.res_ab], yg[r.res_ag]
        path = MPath([(xa + 0.06, y1), (0.5, y1), (0.5, y2), (xg - 0.06, y2)],
                     [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        ax.add_patch(PathPatch(path, fc="none", ec=S.FAMILY_COLOR[r.dominant],
                               lw=0.4 + 2.4 * r.dominant_freq, alpha=0.85, capstyle="round"))
    for df, ys, x, ha, grp in ((ab, ya, xa, "right", "antibody"), (ag, yg, xg, "left", "antigen")):
        for row in df.itertuples():
            col = S.GROUP_COLOR.get(row.role, S.NEUTRAL)
            ax.add_patch(FancyBboxPatch((x - 0.055, ys[row.res_index] - 0.32), 0.11, 0.64,
                                        boxstyle="round,pad=0,rounding_size=0.08", fc=col, ec="none"))
            txt = row.label + (f"  {row.region}" if grp == "antibody" and str(row.region).startswith("CDR") else "")
            ax.text(x + (-0.08 if ha == "right" else 0.08), ys[row.res_index], txt, ha=ha,
                    va="center", fontsize=S.FS_XS)
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(n - 0.3, -0.9)
    ax.text(xa, -0.85, "Paratope", ha="center", fontsize=S.FS_L, fontweight="bold")
    ax.text(xg, -0.85, "Epitope", ha="center", fontsize=S.FS_L, fontweight="bold")
    ax.axis("off")
    fams = [f for f in FAMILY_ORDER if f in set(e.dominant)]
    ax.legend(handles=[Line2D([], [], color=S.FAMILY_COLOR[f], lw=2, label=S.FAMILY_NAME[f])
                       for f in fams], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
              title=f"Dominant interaction (edge width scales with occupancy, shown ≥ {int(min_freq * 100)} %)")
    return fig


# ------------------------------------------------------------------------------
# contact distance time traces (mdciao-style)
# ------------------------------------------------------------------------------
def fig_timetraces(R: Results, n: int = 6):
    cs = R.t("contacts_summary").head(n)
    reps = R.replicas()
    if cs.empty:
        return None
    colors = _rep_colors(reps)
    cols = 3
    rows = int(np.ceil(len(cs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(S.DOUBLE, 1.25 * rows + 0.3),
                             constrained_layout=True, squeeze=False, sharey=True)
    cut = R.cfg["analysis"]["contact_cutoff_A"]
    for ax, row in zip(axes.flat, cs.itertuples()):
        for rep in reps:
            pairs, dist, time = R.contact_distances(rep)
            k = np.where((pairs[:, 0] == row.res_ab) & (pairs[:, 1] == row.res_ag))[0]
            if len(k):
                ax.plot(time, 10 * dist[:, k[0]], color=colors[rep], lw=0.6, label=rep)
        ax.axhline(cut, color=S.INK, lw=0.5, ls=(0, (2, 2)))
        ax.set_title(f"{row.label_ab} – {row.label_ag}  ({100 * row.freq_mean:.0f} %)",
                     fontsize=S.FS_M, fontweight="normal")
        ax.set_xlabel("Time (ns)")
        ax.set_ylim(0, 12)
    for ax in axes[:, 0]:
        ax.set_ylabel("Min. heavy-atom\ndistance (Å)")
    for ax in axes.flat[len(cs):]:
        ax.axis("off")
    fig.legend(handles=[Line2D([], [], color=colors[r], lw=0.8, label=r) for r in reps]
               + [Line2D([], [], color=S.INK, lw=0.5, ls=(0, (2, 2)), label=f"{cut:g} Å contact cut-off")],
               loc="outside upper center", ncol=len(reps) + 1)
    return fig


# ------------------------------------------------------------------------------
# composite summary figure
# ------------------------------------------------------------------------------
def fig_summary(R: Results):
    fig = plt.figure(figsize=(S.DOUBLE, S.DOUBLE * 1.05), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[0.8, 1.6, 1.25], width_ratios=[1, 1, 1, 1])
    q = R.t("qc_timeseries")
    reps = R.replicas()
    colors = _rep_colors(reps)
    a = fig.add_subplot(gs[0, 0:2])
    draw_timeseries(a, q, "dockq", "DockQ", reps, colors)
    S.panel_label(a, "a", x=-0.12)
    b = fig.add_subplot(gs[0, 2:4])
    draw_timeseries(b, q, "irmsd_A", "Interface RMSD (Å)", reps, colors)
    b.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=min(4, len(reps)), borderaxespad=0.2)
    S.panel_label(b, "b", x=-0.12)
    c = fig.add_subplot(gs[1, 0:2])
    draw_contact_map(c, R, None, max_res=25)
    S.panel_label(c, "c", x=-0.3)
    d = fig.add_subplot(gs[1, 2:4])
    draw_flare(d, R, label_top=24)
    S.panel_label(d, "d", x=0.0, y=0.98)
    d.legend(handles=[Line2D([], [], color=S.FAMILY_COLOR[f], lw=2, label=S.FAMILY_NAME[f])
                      for f in FAMILY_ORDER], loc="lower center", bbox_to_anchor=(0.5, -0.08),
             ncol=3)
    e1, e2 = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])
    draw_hotspots(e1, e2, R, "antibody", 12, show_legend=False)
    S.panel_label(e1, "e", x=-0.9)
    f1, f2 = fig.add_subplot(gs[2, 2]), fig.add_subplot(gs[2, 3])
    draw_hotspots(f1, f2, R, "antigen", 12, show_legend=True)
    S.panel_label(f1, "f", x=-0.6)
    return fig


ALL_FIGURES = {
    "fig01_summary": fig_summary,
    "fig02_qc_timeseries": fig_qc,
    "fig03_rmsf_cdr": fig_rmsf,
    "fig04_contact_map": fig_contact_map,
    "fig05_flareplot": fig_flare,
    "fig06_interaction_fingerprint": fig_fingerprint,
    "fig07_hotspots": fig_hotspots,
    "fig08_energy_decomposition": fig_energy,
    "fig09_interaction_network": fig_network,
    "fig10_cdr_contributions": fig_regions,
    "fig11_levy_classes": fig_levy,
    "fig12_contact_timetraces": fig_timetraces,
    "fig13_mmgbsa": fig_mmgbsa,
}


def make_all(cfg) -> list[Path]:
    fc = cfg["figures"]
    S.apply(fc["font"], fc["font_size"], fc.get("palette", "npg"))
    R = Results(cfg.outdir, cfg)
    outdir = cfg.outdir / "figures"
    made = []
    for name, fn in ALL_FIGURES.items():
        try:
            fig = fn(R)
        except Exception as exc:  # one bad panel should not block the rest
            log.exception("Figure %s failed: %s", name, exc)
            plt.close("all")
            continue
        if fig is None:
            log.info("Figure %s skipped (no data)", name)
            continue
        made += S.save(fig, outdir, name, fc["formats"], fc["dpi"])
        log.info("Wrote %s", name)
    if fc.get("render_structure"):
        import importlib.util

        if importlib.util.find_spec("pymol2") is None:      # pip-only install
            log.warning("Structure figures skipped: PyMOL not installed (use envs/environment.yml)")
        else:
            from .structure import render_structure
            made += render_structure(cfg, R)
    return made
