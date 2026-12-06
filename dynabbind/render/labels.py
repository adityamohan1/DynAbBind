"""Matplotlib side of structure labelling.

Scenes write ``<png>.labels.json`` with 3-D anchors already projected to image
pixels (see ``pm.Annotations``). Here the labels become real, editable text in the
figure's font, and are laid out so they never overlap:

* ``side``  - columns left/right of a group's bounding box, leader lines to anchors
  (residue labels on surfaces, where text over the molecule would hide it);
* ``free``  - placed at the anchor, then pushed apart until no two boxes overlap;
  a leader line is drawn when a label had to move away from its anchor;
* ``fixed`` - exactly at the anchor (titles, scale bar, loop names).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.image as mimg
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

LEADER = "#6b6b6b"
LEADER_DARK = "#9aa3b2"


def load(png: Path) -> dict:
    p = Path(png).with_suffix(".labels.json")
    if p.exists():
        with open(p) as fh:
            return json.load(fh)
    return {"items": [], "groups": {}}


def crop(img: np.ndarray, meta: dict, pad: int = 20) -> tuple[np.ndarray, tuple[int, int]]:
    """Trim white margins but keep every label anchor; returns (image, (x0, y0))."""
    H, W = img.shape[:2]
    bg = img[2, 2, :3]
    mask = (np.abs(img[..., :3] - bg) > 0.015).any(-1)
    if not mask.any():
        return img, (0, 0)
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    for it in meta.get("items", []):
        x0, x1 = min(x0, it["x"]), max(x1, it["x"])
        y0, y1 = min(y0, it["y"]), max(y1, it["y"])
    padx = pad + (int(0.10 * W) if any(i["layout"] == "side" for i in meta.get("items", [])) else 0)
    x0, x1 = int(max(0, x0 - padx)), int(min(W, x1 + padx))
    y0, y1 = int(max(0, y0 - pad)), int(min(H, y1 + pad))
    return img[y0:y1, x0:x1], (x0, y0)


def show(ax, png: Path, pad: int = 20, labels: bool = True):
    """imshow a render (cropped) and draw its labels; returns the metadata."""
    ax.axis("off")
    meta = load(png)
    img, off = crop(mimg.imread(str(png)), meta, pad)
    ax.imshow(img, interpolation="lanczos")
    ax.set_xlim(-0.5, img.shape[1] - 0.5)
    ax.set_ylim(img.shape[0] - 0.5, -0.5)
    if labels:
        draw(ax, meta, off)
    return meta


def _style(it: dict, dark: bool = False) -> dict:
    kw = dict(fontsize=it.get("size", 6), color=it.get("color", "#1a1a1a"),
              fontweight=it.get("weight", "normal"), zorder=6, clip_on=False)
    halo = "black" if dark else "white"
    if it.get("box") or it.get("layout") == "side":
        kw["bbox"] = dict(boxstyle="round,pad=0.12", fc=halo, ec="none", alpha=0.6 if dark else 0.85)
    else:   # halo keeps text legible over cartoon of the same hue
        kw["path_effects"] = [pe.withStroke(linewidth=1.6, foreground=halo)]
    return kw


def draw(ax, meta: dict, off=(0, 0)) -> None:
    dark = bool(meta.get("dark"))
    items = [dict(it, x=it["x"] - off[0], y=it["y"] - off[1], dark=dark) for it in meta.get("items", [])]
    if not items:
        return
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    toD, toA = ax.transData.transform, ax.transData.inverted().transform

    for it in items:
        if it["layout"] == "fixed":
            va = "bottom" if it.get("kind") == "title" else "center"
            ax.text(it["x"], it["y"], it["text"], ha="center", va=va, **_style(it, it.get("dark", False)))

    groups = {}
    for it in items:
        if it["layout"] == "side":
            groups.setdefault(it.get("group", ""), []).append(it)
    for g, its in groups.items():
        _side(ax, its, meta.get("groups", {}).get(g), off, toD, toA)

    free = [it for it in items if it["layout"] == "free"]
    if free:
        _free(ax, free, rend, toD, toA)


def _side(ax, its, gbox, off, toD, toA) -> None:
    fig = ax.figure
    A = toD(np.array([[i["x"], i["y"]] for i in its]))
    if gbox:
        c = toD(np.array([[gbox[0] - off[0], gbox[1] - off[1]], [gbox[2] - off[0], gbox[3] - off[1]]]))
        bx0, bx1 = c[:, 0].min(), c[:, 0].max()
    else:
        bx0, bx1 = A[:, 0].min(), A[:, 0].max()
    cx = (bx0 + bx1) / 2
    px = 4 * fig.dpi / 72
    for side in ("left", "right"):
        idx = [k for k, it in enumerate(its)
               if (it.get("side", "auto") == side) or
               (it.get("side", "auto") == "auto" and ((A[k, 0] < cx) == (side == "left")))]
        if not idx:
            continue
        h = max(its[k].get("size", 6) for k in idx) * fig.dpi / 72 * 1.45
        idx.sort(key=lambda k: -A[k, 1])                   # top first (display y up)
        want = A[idx, 1].copy()
        ys = want.copy()
        for _ in range(50):                                 # 1-D spacing, centred on anchors
            for j in range(1, len(ys)):
                ys[j] = min(ys[j], ys[j - 1] - h)
            ys += (want - ys).mean()
            if np.all(np.diff(ys) <= -h + 1e-6):
                break
        x = bx0 - px if side == "left" else bx1 + px
        for k, y in zip(idx, ys):
            it = its[k]
            xy, xyt = toA(A[k]), toA(np.array([x, y]))
            ax.annotate(it["text"], xy=xy, xytext=xyt, ha="right" if side == "left" else "left",
                        va="center", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color=(LEADER_DARK if it.get("dark") else LEADER), shrinkA=1.5, shrinkB=0),
                        **_style(it, it.get("dark", False)))
            ax.plot(*xy, "o", ms=1.4, color=(LEADER_DARK if it.get("dark") else LEADER), zorder=5, clip_on=False)


def _free(ax, its, rend, toD, toA, iters: int = 400) -> None:
    fig = ax.figure
    A = toD(np.array([[i["x"], i["y"]] for i in its]))
    texts = [ax.text(*toA(a), it["text"], ha="center", va="center", **_style(it, it.get("dark", False)))
             for a, it in zip(A, its)]
    P = A.copy()
    for _ in range(iters):
        bb = [t.get_window_extent(rend).expanded(1.3, 1.75) for t in texts]
        moved = False
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a, b = bb[i], bb[j]
                ox = min(a.x1, b.x1) - max(a.x0, b.x0)
                oy = min(a.y1, b.y1) - max(a.y0, b.y0)
                if ox <= 0 or oy <= 0:
                    continue
                moved = True
                d = P[j] - P[i]
                if oy < ox:      # cheaper to separate vertically
                    s = np.sign(d[1]) or (1.0 if j % 2 else -1.0)
                    P[i, 1] -= s * oy / 2 + 0.5
                    P[j, 1] += s * oy / 2 + 0.5
                else:
                    s = np.sign(d[0]) or (1.0 if j % 2 else -1.0)
                    P[i, 0] -= s * ox / 2 + 0.5
                    P[j, 0] += s * ox / 2 + 0.5
        for t, p in zip(texts, P):
            t.set_position(toA(p))
        if not moved:
            break
    for t, a, p, it in zip(texts, A, P, its):
        bb = t.get_window_extent(rend)
        if bb.contains(*a) or np.linalg.norm(p - a) < it.get("size", 6) * fig.dpi / 72 * 0.8:
            continue
        q = np.clip(a, [bb.x0, bb.y0], [bb.x1, bb.y1])      # nearest point of the text box
        ax.plot(*toA(np.array([a, q])).T, lw=0.4, color=(LEADER_DARK if it.get("dark") else LEADER), zorder=5, clip_on=False)


def scene_figure(png: Path, out: Path, name: str, formats, dpi, width_in: float = 3.4) -> list[Path]:
    """One render as a stand-alone annotated figure (same layout rules as the gallery)."""
    from ..plots import style as S

    meta = load(png)
    img, _ = crop(mimg.imread(str(png)), meta)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(width_in, width_in * h / w))
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
    show(ax, png)
    return S.save(fig, out, name, formats, dpi)
