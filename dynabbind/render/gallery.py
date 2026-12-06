"""Render every structure scene and assemble them into lettered, publication
figures with matplotlib-drawn legends and colour bars."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..plots import style as S
from . import apbs, labels, pm, scenes

log = logging.getLogger(__name__)


def _show(ax, path: Path | None, title: str | None = None, letter: str | None = None):
    """Render into a grid cell. Letter and caption sit at the top-left of the *cell*
    (not of the image, whose box depends on its aspect ratio), so panels in a row
    share one baseline and the image hangs from just below it - the same layout as
    the data figures (bold letter, then a plain caption)."""
    from matplotlib.transforms import offset_copy

    fig = ax.figure
    ax.axis("off")
    ax.set_anchor("N")
    cell = ax.get_subplotspec().get_position(fig)
    if title or letter:                       # reserve one text line above the image
        h = (S.FS_PANEL + 5) / 72 / fig.get_figheight()
        ax.set_position([cell.x0, cell.y0, cell.width, cell.height - h])
    tr = fig.transFigure
    if letter:
        fig.text(cell.x0, cell.y1, letter, transform=tr, fontsize=S.FS_PANEL, fontweight="bold",
                 va="top", ha="left")
    if title:
        fig.text(cell.x0, cell.y1, title, fontsize=S.FS_M, color=S.INK, va="top", ha="left",
                 transform=offset_copy(tr, fig=fig, x=(S.FS_PANEL + 3) if letter else 0, y=-0.8,
                                       units="points"))
    if path is None or not Path(path).exists():
        ax.text(0.5, 0.5, "not rendered", ha="center", va="center", color=S.INK2)
        return
    labels.show(ax, path)


def _gradient_bar(fig, rect, colors, ticks, ticklabels, label):
    cax = fig.add_axes(rect)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("g", colors)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, orientation="horizontal",
                                   norm=mpl.colors.Normalize(ticks[0], ticks[-1]))
    cb.set_ticks(ticks)
    cb.set_ticklabels(ticklabels)
    cb.set_label(label, fontsize=S.FS_S)
    cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=S.FS_XS, length=1.5)


def _chain_handles(ctx):
    names = {"heavy": "VH", "light": "VL", "scfv": "scFv", "antigen": "Antigen"}
    roles = list(dict.fromkeys(ctx.roles.values()))
    return [Patch(color=pm.CHAIN_COLORS[r], label=names[r]) for r in roles]


def gallery(ctx: scenes.Ctx, paths: dict, out: Path, formats, dpi) -> list[Path]:
    fig = plt.figure(figsize=(S.DOUBLE, S.DOUBLE * 1.18))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 0.85, 0.85], width_ratios=[0.8, 1.2],
                          hspace=0.12, wspace=0.04, left=0.03, right=0.99, top=0.97, bottom=0.04)
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    c, d = fig.add_subplot(gs[1, :]), fig.add_subplot(gs[2, :])
    _show(a, paths.get("panel_a") or paths.get("overview"), "Complex; epitope surface coloured by hotspot score"
          if paths.get("panel_a") in (None, paths.get("overview")) else "Complex", "a")
    _show(b, paths.get("interface_hbond"), "Paratope surface: H-bond donors/acceptors; epitope residues", "b")
    _show(c, paths.get("openbook_electrostatics"), "Open-book electrostatic potential (APBS)", "c")
    _show(d, paths.get("openbook_footprint"), "Open-book footprint: consensus hotspot score", "d")
    bb = b.get_position()
    _gradient_bar(fig, [bb.x1 - 0.17, bb.y0 + 0.01, 0.15, 0.008], [pm.ACCEPTOR, "#ffffff", pm.DONOR],
                  [0, 0.5, 1], ["Acceptor", "", "Donor"], "H-bond character")
    cb = c.get_position()
    _gradient_bar(fig, [cb.x1 - 0.2, cb.y0 + 0.012, 0.18, 0.008], [pm.ESP_NEG, "#ffffff", pm.ESP_POS],
                  [-5, 0, 5], ["−5", "0", "+5"], "Potential (kT/e)")
    db = d.get_position()
    _gradient_bar(fig, [db.x1 - 0.2, db.y0 + 0.012, 0.18, 0.008], list(pm.HOT_RAMP),
                  [0, 0.5, 1], ["0", "0.5", "1"], "Hotspot score")
    return S.save(fig, out, "fig14_structure_gallery", formats, dpi)


def styles_figure(paths: dict, out: Path, formats, dpi) -> list[Path]:
    """Same complex in the three overview styles, for choosing ``figures.overview_style``."""
    keys = [(k, t) for k, t in (("overview", "Classic: cartoon + hotspot surface"),
                                ("overview_translucent", "Translucent + silhouettes"),
                                ("glow", "Glow: hotspot score as emission")) if paths.get(k)]
    if len(keys) < 2:
        return []
    fig, axes = plt.subplots(1, len(keys), figsize=(S.DOUBLE, S.DOUBLE * 0.5), squeeze=False,
                             gridspec_kw=dict(wspace=0.04))
    for k, (ax, (key, title)) in enumerate(zip(axes[0], keys)):
        _show(ax, paths[key], title, "abc"[k])
    return S.save(fig, out, "fig17_structure_styles", formats, dpi)


def closeup_figure(ctx, pngs: list[Path], out: Path, formats, dpi) -> list[Path]:
    if not pngs:
        return []
    n = len(pngs)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(S.DOUBLE, S.DOUBLE * 0.4 * rows + 0.3),
                             squeeze=False, gridspec_kw=dict(hspace=0.08, wspace=0.03))
    res = ctx.residues.set_index("label")
    for k, (ax, p) in enumerate(zip(axes.flat, pngs)):
        lab = p.stem.split("_", 2)[2]
        lab = f"{lab[0]}:{lab[1:]}"
        reg = res.region.get(lab, "")
        _show(ax, p, f"{lab}  {reg}", "abcdefgh"[k])
    for ax in axes.flat[n:]:
        ax.axis("off")
    fam = [Line2D([], [], color=pm.DASH_COLORS[f], lw=1.5, ls=(0, (2, 1.5)), label=l)
           for f, l in (("hb", "H-bond"), ("sb", "Salt bridge"), ("pi", "π interaction"))]
    fig.legend(handles=fam + _chain_handles(ctx), loc="lower center", ncol=len(fam) + 3,
               fontsize=S.FS_S, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.035, "Labels on dashes: occupancy over all replicas", ha="center",
             fontsize=S.FS_XS, color=S.INK2)
    return S.save(fig, out, "fig15_interaction_closeups", formats, dpi)


def alignment_figure(rows: list[dict], loop: str, out: Path, formats, dpi, name="fig16_alignment"):
    if not rows:
        return []
    n = len(rows)
    fig, axes = plt.subplots(1, n, figsize=(min(S.DOUBLE, 1.6 * n + 0.2), 2.4), squeeze=False,
                             gridspec_kw=dict(wspace=0.03))
    for k, (ax, r) in enumerate(zip(axes[0], rows)):
        _show(ax, r["png"], None, "abcdefghij"[k])
        cell = ax.get_subplotspec().get_position(fig)      # same baseline as the panel letter
        fig.text((cell.x0 + cell.x1) / 2, cell.y1, r["title"], ha="center", va="top",
                 fontsize=S.FS_M, fontweight="bold")
        sub = f"{loop}: {r['seq']}" + ("" if k == 0 else f"\nRMSD {r['rmsd']:.2f} Å")
        ax.text(0.5, -0.02, sub, transform=ax.transAxes, ha="center", va="top", fontsize=S.FS_XS)
    fig.text(0.5, -0.06, f"Superposed on antibody framework Cα; {loop} backbone RMSD vs. first panel "
             "(no refit).", ha="center", fontsize=S.FS_XS, color=S.INK2)
    return S.save(fig, out, name, formats, dpi)


def make_structure_figures(cfg, R) -> list[Path]:
    fc = cfg["figures"]
    S.apply(fc["font"], fc["font_size"], fc.get("palette", "npg"))
    pm.use_palette(fc.get("palette", "npg"))
    sdir = cfg.outdir / "figures" / "structure"
    sdir.mkdir(parents=True, exist_ok=True)
    rep = cfg.outdir / "analysis" / "representative.pdb"
    if not rep.exists():
        log.warning("analysis/representative.pdb missing: run analyze first")
        return []
    ctx = scenes.Ctx(pdb=rep, residues=R.residues, atoms=R.t("interactions_atoms_summary"),
                     outdir=sdir, persistent=cfg["analysis"]["persistent_frac"],
                     ph=float(cfg["system"].get("ph", 7.4)))
    ctx.extra["silhouette"] = float(fc.get("silhouettes", 0.85) or 0.0)
    paths, made = {}, []
    jobs = [("overview", lambda: scenes.overview(ctx)),
            ("overview_translucent", lambda: scenes.overview_translucent(ctx)),
            ("interface_hbond", lambda: scenes.interface_hbond(ctx)),
            ("openbook_footprint", lambda: scenes.openbook(ctx, "footprint"))]
    if fc.get("glow", True):
        jobs.append(("glow", lambda: scenes.glow(ctx)))
    if apbs.available():
        jobs.append(("openbook_electrostatics", lambda: scenes.openbook(ctx, "electrostatics")))
    for name, fn in jobs:
        try:
            paths[name] = fn()
            log.info("rendered %s", name)
        except Exception:
            log.exception("scene %s failed", name)
    for name, png in paths.items():          # each scene also as a stand-alone labelled figure
        if png:
            made += labels.scene_figure(png, sdir, f"{name}_labelled", fc["formats"], fc["dpi"])
    style = fc.get("overview_style", "classic")
    paths["panel_a"] = paths.get({"translucent": "overview_translucent", "glow": "glow"}.get(style, "overview"))
    made += gallery(ctx, paths, cfg.outdir / "figures", fc["formats"], fc["dpi"])
    made += styles_figure(paths, cfg.outdir / "figures", fc["formats"], fc["dpi"])
    try:
        cl = scenes.closeups(ctx, k=int(fc.get("closeups", 4)))
        made += closeup_figure(ctx, cl, cfg.outdir / "figures", fc["formats"], fc["dpi"])
    except Exception:
        log.exception("close-ups failed")
    try:
        structs = [("Start", cfg.outdir / "prep" / "complex_H.pdb")] if \
            (cfg.outdir / "prep" / "complex_H.pdb").exists() and not cfg["analysis"].get("external") else []
        structs += [(f"MD {p.stem.split('_', 1)[1]}", p)
                    for p in sorted((cfg.outdir / "analysis").glob("representative_*.pdb"))]
        loop = fc.get("alignment_loop", "CDR-H3")
        rows = scenes.alignment(ctx, structs, loop)
        made += alignment_figure(rows, loop, cfg.outdir / "figures", fc["formats"], fc["dpi"])
    except Exception:
        log.exception("alignment failed")
    return made
