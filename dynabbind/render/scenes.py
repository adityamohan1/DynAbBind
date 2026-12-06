"""Individual structure scenes. Each function opens its own PyMOL session, renders
one PNG (600 dpi) and saves the matching .pse session."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..plots import style as S
from . import apbs
from . import pm

log = logging.getLogger(__name__)

SPECIFIC = {"sb": "sb", "hbss": "hb", "hbsb": "hb", "hbbb": "hb", "pc": "pi", "ps": "pi",
            "ts": "pi", "wb": "wb"}


@dataclass
class Ctx:
    pdb: Path                         # representative MD frame (hotspot score in B-factor)
    residues: pd.DataFrame            # analysis/tables/residues_hotspots.csv
    atoms: pd.DataFrame               # analysis/tables/interactions_atoms_summary.csv
    outdir: Path
    persistent: float = 0.5
    ph: float = 7.4
    extra: dict = field(default_factory=dict)

    @property
    def roles(self) -> dict:
        return self.residues.drop_duplicates("chain_id").set_index("chain_id").role.to_dict()

    @property
    def ab_chains(self):
        return [c for c, r in self.roles.items() if r != "antigen"]

    @property
    def ag_chains(self):
        return [c for c, r in self.roles.items() if r == "antigen"]

    def chain_of_role(self, role):
        return [c for c, r in self.roles.items() if r == role]

    def top(self, group: str, n: int) -> pd.DataFrame:
        r = self.residues
        d = r[(r.group == group) & r.is_interface.astype(bool)]
        return d.nlargest(n, "hotspot_score")


# ------------------------------------------------------------------------------
# common setup
# ------------------------------------------------------------------------------
def _load(cmd, ctx: Ctx, obj: str = "cplx", path: Path | None = None, outline=False):
    pm.define_colors(cmd)
    pm.style(cmd, outline=outline)
    cmd.load(str(path or ctx.pdb), obj)
    cmd.remove(f"{obj} and (solvent or inorganic)")
    for ch, role in ctx.roles.items():
        cmd.color(f"ch_{role}", f"{obj} and chain {ch}")


def _cdr_shade(cmd, ctx: Ctx, obj: str = "cplx"):
    """CDR loops a shade darker than their chain."""
    r = ctx.residues
    for role in ("heavy", "light", "scfv"):
        chains = ctx.chain_of_role(role)
        if not chains:
            continue
        cdr = r[(r.chain_id.isin(chains)) & r.region.astype(str).str.startswith("CDR")]
        if len(cdr):
            cmd.color(f"cc_{role}", pm.residues_sel(obj, cdr.itertuples()))


def _axes(cmd, ctx: Ctx, obj: str = "cplx"):
    """Interface geometry: paratope/epitope centroids, unit normal (ab->ag), VH->VL axis."""
    ab = pm.chains_sel(obj, ctx.ab_chains)
    ag = pm.chains_sel(obj, ctx.ag_chains)
    para = pm.coords(cmd, f"({ab}) and not hydro and (({ab}) within 5 of ({ag}))")
    epi = pm.coords(cmd, f"({ag}) and not hydro and (({ag}) within 5 of ({ab}))")
    p, e = para.mean(0), epi.mean(0)
    n = (e - p) / np.linalg.norm(e - p)
    hv = ctx.chain_of_role("heavy") or ctx.chain_of_role("scfv")
    lv = ctx.chain_of_role("light")
    if hv and lv:
        v = pm.coords(cmd, pm.chains_sel(obj, lv)).mean(0) - pm.coords(cmd, pm.chains_sel(obj, hv)).mean(0)
    else:  # nanobody / scFv: use the antibody's longest principal axis
        X = pm.coords(cmd, f"({ab}) and name CA")
        v = np.linalg.svd(X - X.mean(0))[2][0]
    v = v - n * (v @ n)
    v /= np.linalg.norm(v)
    return dict(p=p, e=e, c=(p + e) / 2, n=n, v=v, para=para, epi=epi)


def _lc(role: str) -> str:
    return pm.LABEL_COLORS.get(role, "#1a1a1a")


def _short(label: str) -> str:
    return label.split(":")[1]


def _res_tip(cmd, obj: str, r, beyond: float = 0.0) -> np.ndarray:
    """Side-chain atom farthest from CA (label anchor), optionally pushed ``beyond`` Å
    further out along CA->tip so the label does not cover the atoms; CA for glycine."""
    s = pm.res_sel(obj, r.chain_id, r.resseq, r.icode)
    ca = pm.coords(cmd, f"{s} and name CA")
    sc = pm.coords(cmd, f"{s} and sidechain and not hydro")
    if not len(sc) or not len(ca):
        return ca.mean(0) if len(ca) else pm.coords(cmd, s).mean(0)
    tip = sc[np.argmax(np.linalg.norm(sc - ca[0], axis=1))]
    d = tip - ca[0]
    return tip + d / (np.linalg.norm(d) + 1e-9) * beyond


def _chain_labels(ann, cmd, ctx: Ctx, obj: str, names: dict, center: np.ndarray, z: np.ndarray,
                  push: float = 0.55, size: float = 8.0):
    for ch, role in ctx.roles.items():
        label = names.get(role)
        if not label:
            continue
        X = pm.coords(cmd, f"{obj} and chain {ch} and name CA")
        if not len(X):
            continue
        cen = X.mean(0)
        d = cen - center
        d -= z * (d @ z)
        ext = np.linalg.norm(X - cen, axis=1).max()
        ann.add(cen + d / (np.linalg.norm(d) + 1e-9) * ext * push, label, color=_lc(role),
                kind="chain", size=size, weight="bold", layout="free")


def _cdr_labels(ann, cmd, ctx: Ctx, obj: str = "cplx"):
    r = ctx.residues
    cdr = r[(r.group == "antibody") & r.region.astype(str).str.startswith("CDR")]
    for reg, d in cdr.groupby("region"):
        X = pm.coords(cmd, f"{pm.residues_sel(obj, d.itertuples())} and name CA")
        if len(X):
            n = ctx.extra.get("n")
            apex = X[np.argmax(X @ n)] + n * 3 if n is not None else X.mean(0)
            ann.add(apex, str(reg).replace("CDR-", ""), color=_lc(ctx.roles[d.chain_id.iloc[0]]),
                    kind="cdr", size=S.FS_S, layout="free")


def _role_names(ctx: Ctx) -> dict:
    return {"heavy": "VH", "light": "VL", "scfv": "scFv", "antigen": "Antigen"}


# ------------------------------------------------------------------------------
# 1. overview
# ------------------------------------------------------------------------------
def overview(ctx: Ctx) -> Path:
    with pm.session() as cmd:
        ann = pm.Annotations()
        _load(cmd, ctx)
        cmd.remove("hydro")
        g = _axes(cmd, ctx)
        ag = pm.chains_sel("cplx", ctx.ag_chains)
        cmd.show_as("cartoon", "cplx")
        _cdr_shade(cmd, ctx)
        cmd.create("ag_surf", ag)
        cmd.hide("everything", "ag_surf")
        cmd.show("surface", "ag_surf")
        cmd.spectrum("b", pm.hot_spectrum(), "ag_surf", minimum=0.0, maximum=1.0)
        cmd.hide("cartoon", ag)
        z = np.cross(g["n"], g["v"])
        pm.look_along(cmd, z, up_hint=g["n"])         # antigen on top, VH/VL side by side
        ctx.extra["n"] = g["n"]
        _chain_labels(ann, cmd, ctx, "cplx", _role_names(ctx), pm.coords(cmd, "cplx").mean(0), z,
                      push=0.95)
        _cdr_labels(ann, cmd, ctx)
        cmd.zoom("cplx", 6, complete=1)
        return pm.save(cmd, ctx.outdir / "overview.png", 2000, 2400, ann=ann,
                       silhouette=ctx.extra.get("silhouette", 0.0))


def _per_chain_objects(cmd, ctx: Ctx, src: str = "cplx") -> list[str]:
    """One object per chain so each chain gets its own (translucent) surface."""
    objs = []
    for ch, role in ctx.roles.items():
        o = f"ch{ch}"
        cmd.create(o, f"{src} and chain {ch}")
        objs.append(o)
    cmd.delete(src)
    return objs


def _soft_lighting(cmd, dark: bool = False) -> None:
    """ChimeraX 'lighting soft'-like: mostly ambient, no highlights; grazing parts of
    translucent surfaces turn more opaque, which gives them a visible rim."""
    for k, v in dict(ambient=0.62 if not dark else 0.5, direct=0.32, reflect=0.08, specular=0.0,
                     light_count=2, ray_shadows=0, ray_transparency_oblique=1,
                     ray_transparency_oblique_power=3.0, transparency_mode=2,
                     cartoon_loop_radius=0.3, cartoon_oval_length=1.15).items():
        cmd.set(k, v)


def overview_translucent(ctx: Ctx, transparency: float = 0.55) -> Path:
    """Translucent per-chain surfaces over same-hue cartoon, with silhouettes
    (the ChimeraX 'transparency + silhouettes + soft lighting' look)."""
    with pm.session() as cmd:
        ann = pm.Annotations()
        _load(cmd, ctx)
        cmd.remove("hydro")
        g = _axes(cmd, ctx)
        objs = _per_chain_objects(cmd, ctx)
        cmd.hide("everything")
        for o in objs:
            role = ctx.roles[o[2:]]
            cmd.color(f"tr_{role}", o)
            cmd.show("cartoon", o)
            cmd.show("surface", o)
            cmd.set("transparency", transparency, o)
        _soft_lighting(cmd)
        z = np.cross(g["n"], g["v"])
        pm.look_along(cmd, z, up_hint=g["n"])
        center = np.vstack([pm.coords(cmd, o) for o in objs]).mean(0)
        for ch, role in ctx.roles.items():
            X = pm.coords(cmd, f"ch{ch} and name CA")
            d = X.mean(0) - center
            d -= z * (d @ z)
            ext = np.linalg.norm(X - X.mean(0), axis=1).max()
            ann.add(X.mean(0) + d / (np.linalg.norm(d) + 1e-9) * ext * 1.05,
                    _role_names(ctx)[role], color=_lc(role), kind="chain", size=S.FS_L,
                    weight="bold", layout="free")
        cmd.zoom(" or ".join(objs), 8, complete=1)
        return pm.save(cmd, ctx.outdir / "overview_translucent.png", 2000, 2400, ann=ann,
                       silhouette=0.95, inner=0.55)


def glow(ctx: Ctx, n: int = 8, strength: float = 1.6, radius: float = 1.8) -> Path:
    """Dark-background view; the top paratope and epitope hotspot residues glow
    (pm.GLOW_PARATOPE / GLOW_EPITOPE: cool for the antibody, warm for the antigen
    in the npg palette) with an intensity proportional to their hotspot score."""
    with pm.session() as cmd:
        ann = pm.Annotations()
        ann.dark = True
        _load(cmd, ctx)
        cmd.remove("hydro")
        g = _axes(cmd, ctx)
        objs = _per_chain_objects(cmd, ctx)
        cmd.bg_color("glow_bg")
        cmd.hide("everything")
        for o in objs:
            role = ctx.roles[o[2:]]
            cmd.color(f"tr_{role}", o)
            cmd.show("cartoon", o)
            cmd.show("surface", o)
            cmd.set("transparency", 0.8, o)
        _soft_lighting(cmd, dark=True)
        cmd.set("ray_transparency_oblique", 0)
        items = []
        for grp, col in (("antibody", pm.GLOW_PARATOPE), ("antigen", pm.GLOW_EPITOPE)):
            for r in ctx.top(grp, n).itertuples():
                sel = f"{pm.res_sel(f'ch{r.chain_id}', r.chain_id, r.resseq, r.icode)} and (sidechain or name CA)"
                cmd.show("spheres", sel)
                cmd.set("sphere_scale", 0.55, sel)
                cmd.color(f"g_{'p' if grp == 'antibody' else 'e'}", sel)
                items.append({"sel": sel, "color": col, "strength": 0.4 + 2.6 * float(r.hotspot_score)})
                if len(items) <= 4 or (grp == "antigen" and len(items) <= n + 4):
                    ann.add(_res_tip(cmd, f"ch{r.chain_id}", r, beyond=3), _short(r.label),
                            color=col, kind="res", size=S.FS_S, layout="free")
        z = np.cross(g["n"], g["v"])
        pm.look_along(cmd, z, up_hint=g["n"])
        cmd.zoom(" or ".join(objs), 8, complete=1)
        return pm.save(cmd, ctx.outdir / "glow.png", 2000, 2400, ann=ann, glow=items,
                       glow_strength=strength, glow_radius=radius)


# ------------------------------------------------------------------------------
# 2. paratope H-bond donor/acceptor surface with epitope ball-and-stick
# ------------------------------------------------------------------------------
def interface_hbond(ctx: Ctx, n_epitope: int = 12) -> Path:
    """Antibody surface seen from the antigen: chain tints everywhere, H-bond donor
    (magenta) / acceptor (green) atoms on the paratope, epitope as ball-and-stick."""
    with pm.session() as cmd:
        ann = pm.Annotations()
        _load(cmd, ctx)
        g = _axes(cmd, ctx)
        ab = pm.chains_sel("cplx", ctx.ab_chains)
        ag = pm.chains_sel("cplx", ctx.ag_chains)
        near = f"(byres (({ab}) within 8 of ({ag})))"
        for ch, role in ctx.roles.items():
            if role != "antigen":
                cmd.color(f"tint_{role}", f"cplx and chain {ch}")
        # typed while hydrogens are present
        cmd.color("white", near)
        cmd.color("acceptor", f"{near} and (elem O or (resn HIS+HID+HIE and name ND1+NE2 "
                              f"and not (neighbor hydro)))")
        cmd.color("donor", f"{near} and (elem N+O) and (neighbor hydro)")
        cmd.remove("hydro")
        cmd.create("absurf", ab)
        cmd.hide("everything")
        cmd.show("surface", "absurf")
        cmd.set("surface_quality", 1)
        epi = ctx.top("antigen", n_epitope)
        es = pm.residues_sel("cplx", epi.itertuples())
        shown = f"{es} and (sidechain or name CA or (resn GLY and name N+C+O))"
        cmd.show("sticks", shown)
        cmd.show("spheres", shown)
        cmd.set("sphere_scale", 0.28, es)
        cmd.set("stick_radius", 0.17, es)
        cmd.color("grey35", f"{es} and elem C")
        cmd.color("red", f"{es} and elem O")
        cmd.color("blue", f"{es} and elem N")
        cmd.color("yellow", f"{es} and elem S")
        # viewer on the antigen side; VH left, VL right
        pm.look_along(cmd, g["n"], up_hint=np.cross(g["n"], g["v"]))
        cmd.zoom(f"{near} or {es}", 9, complete=1)
        _chain_labels(ann, cmd, ctx, "cplx", {"heavy": "VH", "light": "VL", "scfv": "scFv"},
                      g["p"], g["n"], push=0.55)
        for r in epi.itertuples():
            ann.add(_res_tip(cmd, "cplx", r), _short(r.label), color=_lc("antigen"),
                    group="epi", layout="side", size=S.FS_S)
        ann.extent("epi", pm.coords(cmd, f"{es} or ({near} and name CA)"))
        return pm.save(cmd, ctx.outdir / "interface_hbond.png", 2400, 2000, ann=ann,
                       silhouette=ctx.extra.get("silhouette", 0.0))


# ------------------------------------------------------------------------------
# 3/4. open-book: electrostatics and hotspot footprint
# ------------------------------------------------------------------------------
def _openbook_geometry(cmd, ctx: Ctx):
    """Split partners, rotate each binding face toward the viewer about a shared
    hinge, separate them, and return the screen basis."""
    g = _axes(cmd, ctx)
    n, A = g["n"], g["v"]                 # x_screen = n (ab -> ag), y_screen = hinge
    z = np.cross(n, A)
    ab = pm.chains_sel("cplx", ctx.ab_chains)
    ag = pm.chains_sel("cplx", ctx.ag_chains)
    cmd.create("ab", f"({ab}) and not hydro")
    cmd.create("ag", f"({ag}) and not hydro")
    cmd.delete("cplx")
    R_ab = pm.rotation_to(n, z)          # paratope normal (toward antigen) -> viewer
    R_ag = pm.rotation_to(-n, z)         # epitope normal (toward antibody) -> viewer
    pm.transform_object(cmd, "ab", R_ab, g["p"], np.zeros(3))
    pm.transform_object(cmd, "ag", R_ag, g["e"], np.zeros(3))
    # separate along x so the two faces sit side by side with a gap
    Xab, Xag = pm.coords(cmd, "ab"), pm.coords(cmd, "ag")
    half_ab = np.abs((Xab - g["p"]) @ n).max()
    half_ag = np.abs((Xag - g["e"]) @ n).max()
    gap = 12.0
    c = g["c"]
    pm.transform_object(cmd, "ab", np.eye(3), np.zeros(3), (c - g["p"]) - n * (half_ab + gap / 2))
    pm.transform_object(cmd, "ag", np.eye(3), np.zeros(3), (c - g["e"]) + n * (half_ag + gap / 2))
    return dict(g=g, x=n, y=A, z=z, c=c)


def _footprint_outline(cmd, name: str, obj: str, partner_atoms_sel: str, basis: dict, color="#1a1a1a"):
    X = pm.coords(cmd, partner_atoms_sel)
    if len(X) < 3:
        return
    B = np.stack([basis["x"], basis["y"], basis["z"]])        # rows = screen axes
    loc = (X - basis["c"]) @ B.T
    hull = pm.convex_hull_2d(loc[:, :2])
    curve = pm.smooth_closed(loc[hull, :2], pad=2.0)
    zz = pm.coords(cmd, obj) @ basis["z"] - basis["c"] @ basis["z"]
    zl = np.full(len(curve), zz.max() + 4.0)
    pts = basis["c"] + np.c_[curve, zl] @ B
    pm.cgo_cylinder_path(cmd, name, pts, radius=0.35, color=color)




def _scale_bar(cmd, ann, basis: dict, obj: str, length=10.0):
    B = np.stack([basis["x"], basis["y"], basis["z"]])
    loc = (pm.coords(cmd, obj) - basis["c"]) @ B.T
    x0, y0, z0 = loc[:, 0].min(), loc[:, 1].min() - 6, loc[:, 2].max() + 4
    a = basis["c"] + np.array([x0, y0, z0]) @ B
    b = basis["c"] + np.array([x0 + length, y0, z0]) @ B
    pm.cgo_cylinder_path(cmd, "scalebar", np.array([a, b]), radius=0.45, closed=False)
    ann.add((a + b) / 2 - basis["y"] * 2.5, "1 nm", kind="scale", layout="fixed", size=S.FS_S)


def openbook(ctx: Ctx, mode: str = "electrostatics", n_labels: int = 8) -> Path | None:
    """mode: 'electrostatics' (APBS, ±5 kT/e) or 'footprint' (hotspot score)."""
    with pm.session() as cmd:
        ann = pm.Annotations()
        _load(cmd, ctx)
        cmd.remove("hydro")
        # remember interface atoms before the partners are moved apart
        # (atom properties p.* are Incentive-only, so the text_type field is used)
        ab = pm.chains_sel("cplx", ctx.ab_chains)
        ag = pm.chains_sel("cplx", ctx.ag_chains)
        cmd.alter("cplx", "text_type = ''")
        cmd.alter(f"({ab}) within 4.5 of ({ag})", "text_type = 'IF'")
        cmd.alter(f"({ag}) within 4.5 of ({ab})", "text_type = 'IF'")
        basis = _openbook_geometry(cmd, ctx)
        cmd.hide("everything")
        cmd.show("surface", "ab or ag")
        cmd.set("surface_quality", 1)
        if mode == "electrostatics":
            work = ctx.outdir / "apbs"
            work.mkdir(parents=True, exist_ok=True)
            maps = {}
            for obj in ("ab", "ag"):
                p = work / f"openbook_{obj}.pdb"
                cmd.save(str(p), obj)
                maps[obj] = apbs.potential_map(p, work, ctx.ph)
            if not all(maps.values()):
                return None
            # sample the potential one probe radius above the surface (smooth patches,
            # as in the APBS plugin) instead of at the vertex itself
            cmd.set("surface_ramp_above_mode", 1)
            for obj, dx in maps.items():
                cmd.load(str(dx), f"{obj}_map")
                cmd.ramp_new(f"{obj}_esp", f"{obj}_map", [-5, 0, 5], ["esp_neg", "white", "esp_pos"])
                cmd.set("surface_color", f"{obj}_esp", obj)
            cmd.disable("ab_esp ag_esp")
        else:
            cmd.spectrum("b", pm.hot_spectrum(), "ab or ag", minimum=0.0, maximum=1.0)
        _footprint_outline(cmd, "fp_ab", "ab", "ab and text_type IF", basis)
        _footprint_outline(cmd, "fp_ag", "ag", "ag and text_type IF", basis)
        pm.look_along(cmd, basis["z"], up_hint=basis["y"])
        _scale_bar(cmd, ann, basis, "ab")
        B = np.stack([basis["x"], basis["y"], basis["z"]])
        for obj, grp, title, side in (("ab", "antibody", "Paratope", "left"),
                                      ("ag", "antigen", "Epitope", "right")):
            X = pm.coords(cmd, obj)
            loc = (X - basis["c"]) @ B.T
            top = basis["c"] + np.array([loc[:, 0].mean(), loc[:, 1].max() + 3, loc[:, 2].max()]) @ B
            ann.add(top, title, kind="title", layout="fixed", size=S.FS_M, weight="bold")
            ann.extent(obj, X)
            for r in ctx.top(grp, n_labels).itertuples():
                if len(pm.coords(cmd, pm.res_sel(obj, r.chain_id, r.resseq, r.icode))):
                    ann.add(_res_tip(cmd, obj, r), _short(r.label), color=_lc(ctx.roles[r.chain_id]),
                            group=obj, layout="side", side=side, size=S.FS_S)
        cmd.zoom("ab or ag", 10 + 0.12 * _span(cmd, "ab or ag", basis["x"]), complete=1)
        return pm.save(cmd, ctx.outdir / f"openbook_{mode}.png", 3000, 1700, ann=ann,
                       silhouette=ctx.extra.get("silhouette", 0.0))


def _span(cmd, sel, axis) -> float:
    v = pm.coords(cmd, sel) @ axis
    return float(v.max() - v.min())


# ------------------------------------------------------------------------------
# 5. residue-level close-ups of the most persistent specific interactions
# ------------------------------------------------------------------------------
def _closeup_sets(ctx: Ctx, k: int, min_freq: float):
    a = ctx.atoms
    if a.empty:
        return []
    direct = [k for k, v in SPECIFIC.items() if v != "wb"]   # waters are not drawn
    a = a[a.itype.isin(direct) & (a.freq_mean >= min_freq)].copy()
    if a.empty:
        return []
    a["family"] = a.itype.map(SPECIFIC)
    score = a.groupby("res_ab").freq_mean.sum().sort_values(ascending=False)
    used, sets = set(), []
    for anchor in score.index:
        if anchor in used:
            continue
        partners = set(a.loc[a.res_ab == anchor, "res_ag"])
        sub = a[a.res_ag.isin(partners)]
        sub = sub[sub.res_ab.isin(set(sub.groupby("res_ab").freq_mean.sum().nlargest(3).index) | {anchor})]
        used |= set(sub.res_ab)
        sets.append((anchor, sub))
        if len(sets) == k:
            break
    return sets


def closeups(ctx: Ctx, k: int = 4, min_freq: float = 0.3) -> list[Path]:
    out = []
    res = ctx.residues.set_index("res_index")
    for i, (anchor, sub) in enumerate(_closeup_sets(ctx, k, min_freq)):
        with pm.session() as cmd:
            ann = pm.Annotations()
            _load(cmd, ctx)
            cmd.remove("hydro and not (neighbor elem N+O)")
            rows = res.loc[sorted(set(sub.res_ab) | set(sub.res_ag))].reset_index()
            sel = pm.residues_sel("cplx", rows.itertuples())
            cmd.hide("everything")
            cmd.show("cartoon")
            cmd.set("cartoon_transparency", 0.6)
            cmd.set("cartoon_side_chain_helper", 0)   # keep backbone sticks that carry H-bonds
            bb_needed = set(zip(sub.res_ab, sub.name_ab)) | set(zip(sub.res_ag, sub.name_ag))
            cmd.show("sticks", f"{sel} and (sidechain or name CA)")
            for r, nm in bb_needed:
                rr = res.loc[r]
                if nm in ("N", "O", "C", "OXT"):
                    cmd.show("sticks", f"{pm.res_sel('cplx', rr.chain_id, rr.resseq, rr.icode)} and "
                                       f"(name N+CA+C+O or (hydro and neighbor name N))")
            cmd.hide("sticks", "hydro and not (neighbor (elem N+O))")
            for r in rows.itertuples():
                role = ctx.roles[r.chain_id]
                cmd.color(f"cc_{role}", f"{pm.res_sel('cplx', r.chain_id, r.resseq, r.icode)} and elem C")
            cmd.color("red", f"{sel} and elem O")
            cmd.color("blue", f"{sel} and elem N")
            cmd.color("white", f"{sel} and hydro")
            cmd.color("yellow", f"{sel} and elem S")
            cmd.set("stick_radius", 0.22, sel)
            # one dash per distinct atom pair; one occupancy label per residue pair + family
            best = {}
            for j, a in enumerate(sub.itertuples()):
                ra, rb = res.loc[a.res_ab], res.loc[a.res_ag]
                fam = SPECIFIC[a.itype]
                s1 = f"{pm.res_sel('cplx', ra.chain_id, ra.resseq, ra.icode)} and name {a.name_ab}"
                s2 = f"{pm.res_sel('cplx', rb.chain_id, rb.resseq, rb.icode)} and name {a.name_ag}"
                if fam == "pi":   # ring: use the side-chain centroid
                    s1 = f"{pm.res_sel('cplx', ra.chain_id, ra.resseq, ra.icode)} and sidechain and not name CB"
                    s2 = f"{pm.res_sel('cplx', rb.chain_id, rb.resseq, rb.icode)} and sidechain and not name CB"
                X1, X2 = pm.coords(cmd, s1), pm.coords(cmd, s2)
                if not len(X1) or not len(X2):
                    continue
                p1, p2 = X1.mean(0), X2.mean(0)
                cmd.pseudoatom(f"pa{j}", pos=p1.tolist())
                cmd.pseudoatom(f"pb{j}", pos=p2.tolist())
                cmd.distance(f"d{j}", f"pa{j}", f"pb{j}")
                cmd.hide("labels", f"d{j}")
                cmd.set("dash_color", f"dc_{fam}", f"d{j}")
                cmd.hide("everything", f"pa{j} or pb{j}")
                key = (a.res_ab, a.res_ag, fam)
                if key not in best or a.freq_mean > best[key][0]:
                    best[key] = (a.freq_mean, (p1 + p2) / 2)
            for (_, _, fam), (f, mid) in best.items():
                ann.add(mid, f"{100 * f:.0f}%", color=pm.DASH_COLORS[fam], kind="occ", size=S.FS_XS,
                        layout="free", box=True)
            for r in rows.itertuples():
                role = ctx.roles[r.chain_id]
                reg = str(r.region)
                tag = f" ({reg.replace('CDR-', '')})" if reg.startswith("CDR") else ""
                ann.add(_res_tip(cmd, "cplx", r, beyond=2.5), f"{_short(r.label)}{tag}", color=_lc(role),
                        kind="res", size=S.FS_S, weight="bold", layout="free")
            cmd.orient(f"{sel} and not hydro")
            cmd.zoom(f"{sel} and not hydro", 3.5, complete=1)
            cmd.clip("atoms", 10, f"{sel} and not hydro")  # drop cartoon clutter in front/behind
            ra = res.loc[anchor]
            name = f"closeup_{i + 1}_{ra.label.replace(':', '')}"
            out.append(pm.save(cmd, ctx.outdir / f"{name}.png", 2000, 1600, ann=ann))
    return out


# ------------------------------------------------------------------------------
# 6. structural alignment panels
# ------------------------------------------------------------------------------
def alignment(ctx: Ctx, structures: list[tuple[str, Path]], loop_region: str = "CDR-H3") -> list[dict]:
    """Superpose each structure on the first via antibody framework C-alphas and
    report the backbone RMSD of ``loop_region`` without refitting. Panel k > 0 shows
    structure k in colour over the first structure in grey."""
    r = ctx.residues
    loop = r[r.region == loop_region]
    fw = r[(r.group == "antibody") & ~r.region.astype(str).str.startswith("CDR")]
    out = []
    with pm.session() as cmd:
        pm.define_colors(cmd)
        pm.style(cmd)
        for k, (title, path) in enumerate(structures):
            cmd.load(str(path), f"s{k}")
            cmd.remove(f"s{k} and (hydro or solvent or inorganic)")
        ref_fw = f"{pm.residues_sel('s0', fw.itertuples())} and name CA"
        loop_bb = lambda o: f"{pm.residues_sel(o, loop.itertuples())} and name N+CA+C+O"  # noqa: E731
        rows = []
        for k, (title, path) in enumerate(structures):
            o = f"s{k}"
            if k:
                cmd.pair_fit(f"{pm.residues_sel(o, fw.itertuples())} and name CA", ref_fw)
                a, b = pm.coords(cmd, loop_bb(o)), pm.coords(cmd, loop_bb("s0"))
                rmsd = float(np.sqrt(((a - b) ** 2).sum(1).mean())) if len(a) == len(b) and len(a) else np.nan
            else:
                rmsd = 0.0
            rows.append({"title": title, "rmsd": rmsd, "seq": "".join(loop.aa) if len(loop) else ""})
        g = _axes(cmd, ctx, "s0")
        loop_role = ctx.roles.get(loop.chain_id.iloc[0], "heavy") if len(loop) else "heavy"
        for k in range(len(structures)):
            ann = pm.Annotations()
            cmd.disable("all")
            objs = ["s0"] if k == 0 else ["s0", f"s{k}"]
            for o in objs:
                cmd.enable(o)
                cmd.hide("everything", o)
            top = objs[-1]
            ls = pm.residues_sel(top, loop.itertuples())
            if k:   # reference in grey underneath
                cmd.show("cartoon", "s0")
                cmd.set("cartoon_color", "grey70", "s0")
                cmd.set("cartoon_transparency", 0.55, "s0")
                cmd.set("cartoon_color", "grey45", pm.residues_sel("s0", loop.itertuples()))
            cmd.show("cartoon", top)
            for ch, role in ctx.roles.items():
                cmd.set("cartoon_color", f"ch_{role}", f"{top} and chain {ch}")
                cmd.color(f"ch_{role}", f"{top} and chain {ch}")
            cmd.set("cartoon_transparency", 0.5 if k else 0.35, top)
            cmd.set("cartoon_transparency", 0.0, ls)
            cmd.set("cartoon_color", f"cc_{loop_role}", ls)
            cmd.show("sticks", f"{ls} and not name N+C+O")
            cmd.color(f"cc_{loop_role}", f"{ls} and elem C")
            cmd.color("red", f"{ls} and elem O")
            cmd.color("blue", f"{ls} and elem N")
            cmd.color("yellow", f"{ls} and elem S")
            pm.look_along(cmd, np.cross(g["n"], g["v"]), up_hint=g["n"])
            cmd.zoom(pm.residues_sel("s0", loop.itertuples()), 14, complete=1)
            if len(loop):
                ann.add(pm.coords(cmd, f"{ls} and name CA").mean(0) + g["n"] * 9,
                        loop_region.replace("CDR-", ""), color=_lc(loop_role), kind="cdr", size=S.FS_S,
                        weight="bold", layout="fixed")
            p = pm.save(cmd, ctx.outdir / f"alignment_{k}.png", 1400, 1600, ann=ann)
            out.append({**rows[k], "png": p})
    return out
