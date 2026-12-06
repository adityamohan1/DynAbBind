"""Publication style shared by every DynAbBind figure (data, structure and variant figures).

Visual language
---------------
* Type: one family (Arial, editable Type 42 / SVG text) on a fixed scale derived
  from ``figures.font_size`` (default 7 pt): FS_XS 5.5 (dense residue labels,
  annotations) · FS_S 6 (ticks, legends, structure labels) · FS_M 7 (axis labels,
  panel titles) · FS_L 8 (bold headings) · FS_PANEL 9 (bold panel letters).
* Hue carries meaning and is never decorative. It is reserved for
  (1) interaction families (fixed slots, identical in data plots, structure dashes
  and legends), (2) the hotspot ramp (white -> red) and (3) chain identity in
  structure renders (VH / VL / antigen, see ``dynabbind.render.pm``).
* Everything else (replicas, energy terms, Levy classes, CDR vs framework,
  WT vs variant) is drawn in neutral inks, so a coloured mark always means an
  interaction family.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1 / 25.4
SINGLE = 89 * MM      # single column width (in)
ONE_HALF = 120 * MM
DOUBLE = 183 * MM     # double column width (in)

# Categorical slots (validated order: adjacent pairs pass CVD ΔE ≥ 8)
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK3 = "#4d4d4d"
INK2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#b3b3b3"

# Interaction families -> fixed slots; vdW is background (neutral grey)
FAMILY_COLOR = {"sb": SLOTS[0], "hb": SLOTS[1], "pi": SLOTS[2], "hp": SLOTS[3],
                "wb": SLOTS[4], "vdw": NEUTRAL}
FAMILY_NAME = {"sb": "Salt bridge", "hb": "H-bond", "pi": "π (cation/stack)",
               "hp": "Hydrophobic", "wb": "Water bridge", "vdw": "van der Waals"}
# Levy classes are structural, not chemical -> ordinal greys (most buried darkest)
LEVY_COLOR = {"core": "#3d3d3d", "support": "#7a7a7a", "rim": "#b8b8b8",
              "interior": "#dedede", "surface": "#f2f2f2"}
# Replicas: neutral inks (<= 4 distinguishable); beyond that thin grey + bold mean
REPLICA_COLORS = ["#262626", "#8c8c8c", "#5c5c5c", "#b8b8b8"]
# Energy terms (fig08): vdW uses the vdW family grey, electrostatics a dark ink
ENERGY_COLOR = {"vdw": NEUTRAL, "elec": INK3, "total": INK}
# Antibody regions (fig10): CDR dark, framework light
REGION_COLOR = {"cdr": INK3, "fr": NEUTRAL}

# Type scale (pt); recomputed from the base size in apply()
FS_XS, FS_S, FS_M, FS_L, FS_PANEL = 5.5, 6.0, 7.0, 8.0, 9.0
# Chains/groups are greys so that hue is reserved for interaction families
GROUP_COLOR = {"heavy": "#4d4d4d", "light": "#8f8f8f", "scfv": "#4d4d4d", "antigen": "#bdbdbd"}
# Sequential ramp is neutral so the interaction-family hues drawn on top stay legible
SEQ_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "seq_grey", ["#f2f2f2", "#bdbdbd", "#737373", "#252525"])
CDR_SHADE = "#eef3fb"
# Diverging (favourable -> neutral grey -> unfavourable), used by variant comparisons
DIVERGING = ["#257de0", "#9cc3ef", "#e6e6e6", "#f5ab84", "#c4511a"]

# Palettes for the data figures. "npg" keeps the hue identities of the Nature
# Publishing Group set (navy, red, teal, earth, cyan, salmon, slate, brown) but
# nudges OKLCH lightness/chroma so the order passes the categorical checks
# (lightness band, chroma >= 0.10, adjacent CVD dE >= 10.4, normal-vision dE >= 21).
PALETTES = {
    "classic": dict(slots=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
                    cdr_shade="#eef3fb",
                    diverging=["#257de0", "#9cc3ef", "#e6e6e6", "#f5ab84", "#c4511a"]),
    "npg": dict(slots=["#35549a", "#e74c36", "#009078", "#dba751", "#3dadcf", "#f2987c", "#686cb4", "#925019"],
                cdr_shade="#eef1f7",
                diverging=["#35549a", "#9fb0d6", "#e9e9e9", "#f2b0a0", "#c63a26"]),
}
PALETTE = "classic"


def replica_colors(reps) -> dict:
    """Replica -> ink. Up to four get distinct greys; more share one grey (a mean is drawn)."""
    if len(reps) <= len(REPLICA_COLORS):
        return {r: REPLICA_COLORS[i] for i, r in enumerate(reps)}
    return {r: NEUTRAL for r in reps}


def use_palette(name: str = "npg") -> None:
    """Switch the data-figure palette in place (all modules read S.<NAME> at call time)."""
    global CDR_SHADE, PALETTE
    if name not in PALETTES:
        raise ValueError(f"unknown palette {name!r}; choose from {list(PALETTES)}")
    P = PALETTES[name]
    SLOTS[:] = P["slots"]
    DIVERGING[:] = P["diverging"]
    FAMILY_COLOR.update({"sb": SLOTS[0], "hb": SLOTS[1], "pi": SLOTS[2], "hp": SLOTS[3], "wb": SLOTS[4]})
    CDR_SHADE = P["cdr_shade"]
    PALETTE = name


def apply(font: str = "Arial", size: float = 7.0, palette: str | None = None) -> None:
    global FS_XS, FS_S, FS_M, FS_L, FS_PANEL
    if palette:
        use_palette(palette)
    FS_XS, FS_S, FS_M, FS_L, FS_PANEL = size - 1.5, size - 1, size, size + 1, size + 2
    sans = [font, "Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": sans,
        "mathtext.fontset": "custom",          # ΔG$_{x}$ etc. in the same face, not DejaVu
        "mathtext.rm": sans[0],
        "mathtext.it": f"{sans[0]}:italic",
        "mathtext.bf": f"{sans[0]}:bold",
        "mathtext.cal": sans[0],
        "mathtext.sf": sans[0],
        "mathtext.default": "regular",
        "axes.unicode_minus": True,
        "font.size": size,
        "axes.titlesize": FS_L,
        "axes.titleweight": "bold",
        "axes.labelsize": FS_M,
        "xtick.labelsize": FS_S,
        "ytick.labelsize": FS_S,
        "legend.fontsize": FS_S,
        "legend.title_fontsize": FS_S,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.0,
        "lines.solid_capstyle": "round",
        "patch.linewidth": 0,
        "pdf.fonttype": 42,      # editable text in Illustrator
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
        "axes.prop_cycle": mpl.cycler(color=SLOTS),
    })


def panel_label(ax, letter: str, x: float = -0.12, y: float = 1.04) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS_PANEL,
            fontweight="bold", va="bottom", ha="left")


def save(fig, outdir: Path, name: str, formats=("pdf", "svg", "png"), dpi: int = 600) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = outdir / f"{name}.{fmt}"
        fig.savefig(p, dpi=dpi if fmt in ("png", "tif", "tiff") else None)
        paths.append(p)
    plt.close(fig)
    return paths
