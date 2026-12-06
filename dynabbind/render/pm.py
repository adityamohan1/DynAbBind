"""PyMOL session helpers: style preset, colours, selections, camera, CGO overlays."""
from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np

# Structure palettes. Each chain has a dark (labels), mid (cartoon/carbons) and light
# (translucent surface / tint) shade of one hue; interaction dashes reuse the family
# colours of the data figures so a colour means the same thing everywhere.
STRUCT_PALETTES = {
    "classic": dict(
        CHAIN_COLORS={"heavy": "#d9a520", "light": "#6b5bbf", "scfv": "#d9a520", "antigen": "#c9c9c9"},
        CARBON_COLORS={"heavy": "#c48f0c", "light": "#5a49b0", "scfv": "#c48f0c", "antigen": "#7f9c8f"},
        LABEL_COLORS={"heavy": "#8a6200", "light": "#46379a", "scfv": "#8a6200", "antigen": "#44695a"},
        DASH_COLORS={"hb": "#1a1a1a", "sb": "#257de0", "pi": "#00a888", "wb": "#ee7fac"},
        TRANSLUCENT={"heavy": "#e2a516", "light": "#7363d8", "scfv": "#e2a516", "antigen": "#3fa58c"},
        TINT={"heavy": "#f3e3b8", "light": "#dcd7f0", "scfv": "#f3e3b8", "antigen": "#e6e6e6"},
        DONOR="#e040c8", ACCEPTOR="#29b84a",
        HOT_RAMP=["#ffffff", "#c0392b"],
        ESP_NEG="#b2182b", ESP_POS="#2166ac",
        GLOW_PARATOPE="#ffb02e", GLOW_EPITOPE="#3fd0ff", GLOW_BG="#0c0f16"),
    # Nature Publishing Group hues: antibody cool (navy VH, teal VL), antigen warm
    # (salmon/red); hotspots and negative potential in NPG red, positive in navy.
    "npg": dict(
        CHAIN_COLORS={"heavy": "#4a68ad", "light": "#26a08c", "scfv": "#4a68ad", "antigen": "#d9cfc7"},
        CARBON_COLORS={"heavy": "#3a5aa3", "light": "#108e7a", "scfv": "#3a5aa3", "antigen": "#c0644b"},
        LABEL_COLORS={"heavy": "#2c4580", "light": "#00705d", "scfv": "#2c4580", "antigen": "#a63d27"},
        DASH_COLORS={"hb": "#1a1a1a", "sb": "#35549a", "pi": "#009078", "wb": "#3dadcf"},
        TRANSLUCENT={"heavy": "#5b79bd", "light": "#2fae98", "scfv": "#5b79bd", "antigen": "#ec8a70"},
        TINT={"heavy": "#dde3f1", "light": "#d3ede7", "scfv": "#dde3f1", "antigen": "#f6e1d9"},
        DONOR="#b04a96", ACCEPTOR="#3dadcf",            # donor muted magenta (keeps the usual magenta/green-blue convention)
        HOT_RAMP=["#ffffff", "#f8cdbf", "#f2987c", "#e74c36", "#b0301e"],
        ESP_NEG="#c63a26", ESP_POS="#35549a",
        GLOW_PARATOPE="#5fd0f2", GLOW_EPITOPE="#ff9a6e", GLOW_BG="#0c0f16"),
}
CHAIN_COLORS: dict = {}
CARBON_COLORS: dict = {}
LABEL_COLORS: dict = {}
DASH_COLORS: dict = {}
TRANSLUCENT: dict = {}
TINT: dict = {}
HOT_RAMP: list = []


def use_palette(name: str = "npg") -> None:
    """Switch the structure palette (scenes read pm.<NAME> at call time)."""
    if name not in STRUCT_PALETTES:
        raise ValueError(f"unknown palette {name!r}; choose from {list(STRUCT_PALETTES)}")
    for k, v in STRUCT_PALETTES[name].items():
        if isinstance(v, dict):
            globals()[k].clear()
            globals()[k].update(v)
        elif isinstance(v, list):
            globals()[k][:] = v
        else:
            globals()[k] = v
    globals()["HOT_LOW"], globals()["HOT_HIGH"] = HOT_RAMP[0], HOT_RAMP[-1]


def hot_spectrum() -> str:
    """PyMOL spectrum palette string for the hotspot ramp (colours from define_colors)."""
    return " ".join(f"hot{i}" for i in range(len(HOT_RAMP)))


use_palette("npg")


@contextlib.contextmanager
def session():
    import pymol2

    p = pymol2.PyMOL()
    p.start()
    try:
        yield p.cmd
    finally:
        p.stop()


def rgb(hexcol: str) -> list[float]:
    h = hexcol.lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def define_colors(cmd) -> None:
    for d, pre in ((CHAIN_COLORS, "ch_"), (CARBON_COLORS, "cc_"), (LABEL_COLORS, "lc_"),
                   (DASH_COLORS, "dc_")):
        for k, v in d.items():
            cmd.set_color(f"{pre}{k}", rgb(v))
    cmd.set_color("donor", rgb(DONOR))
    cmd.set_color("acceptor", rgb(ACCEPTOR))
    cmd.set_color("hot_hi", rgb(HOT_HIGH))
    for i, c in enumerate(HOT_RAMP):
        cmd.set_color(f"hot{i}", rgb(c))
    cmd.set_color("esp_neg", rgb(ESP_NEG))
    cmd.set_color("esp_pos", rgb(ESP_POS))
    for k, v in TINT.items():
        cmd.set_color(f"tint_{k}", rgb(v))
    for k, v in TRANSLUCENT.items():
        cmd.set_color(f"tr_{k}", rgb(v))
    cmd.set_color("glow_bg", rgb(GLOW_BG))
    cmd.set_color("g_p", rgb(GLOW_PARATOPE))
    cmd.set_color("g_e", rgb(GLOW_EPITOPE))


def style(cmd, outline: bool = False) -> None:
    s = cmd.set
    cmd.bg_color("white")
    s("ray_opaque_background", 1)
    s("orthoscopic", 1)
    s("antialias", 2)
    s("ray_trace_mode", 1 if outline else 0)
    s("ray_trace_gain", 0.006)
    s("ray_trace_color", "black")
    s("ray_shadows", 0)
    s("depth_cue", 0)
    s("ambient", 0.42)
    s("direct", 0.55)
    s("reflect", 0.25)
    s("specular", 0.12)
    s("shininess", 12)
    s("light_count", 2)
    s("cartoon_fancy_helices", 1)
    s("cartoon_smooth_loops", 1)
    s("cartoon_discrete_colors", 1)
    s("cartoon_oval_length", 1.2)
    s("cartoon_rect_length", 1.3)
    s("cartoon_loop_radius", 0.25)
    s("cartoon_side_chain_helper", 1)
    s("stick_radius", 0.2)
    s("stick_h_scale", 0.8)
    s("sphere_scale", 0.22)
    s("valence", 0)
    s("surface_quality", 1)
    s("transparency_mode", 2)
    s("dash_radius", 0.075)
    s("dash_gap", 0.28)
    s("dash_length", 0.32)
    s("dash_round_ends", 1)
    s("label_font_id", 7)
    s("label_size", 26)
    s("label_color", "black")
    s("float_labels", 1)
    s("label_outline_color", "white")
    s("ray_label_specular", 0)
    s("fog", 0)


def res_sel(obj: str, chain: str, resseq, icode: str = "") -> str:
    ic = (icode or "").strip()
    return f"({obj} and chain {chain} and resi \\{resseq}{ic})"


def residues_sel(obj: str, rows) -> str:
    parts = [res_sel(obj, r.chain_id, r.resseq, r.icode) for r in rows]
    return "(" + " or ".join(parts) + ")" if parts else "none"


def chains_sel(obj: str, chains) -> str:
    return f"({obj} and chain {'+'.join(chains)})" if chains else "none"


def coords(cmd, sel: str) -> np.ndarray:
    c = cmd.get_coords(sel)
    return np.zeros((0, 3)) if c is None else np.asarray(c)


def look_along(cmd, toward_viewer: np.ndarray, up_hint: np.ndarray | None = None) -> None:
    """Rotate the camera so ``toward_viewer`` (model space) points out of the screen."""
    z = toward_viewer / np.linalg.norm(toward_viewer)
    a = up_hint if up_hint is not None else (np.array([0, 0, 1.0]) if abs(z[2]) < 0.9
                                              else np.array([1.0, 0, 0]))
    y = a - z * (a @ z)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(z, [1.0, 0, 0])
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    M = np.array([x, y, z])
    v = list(cmd.get_view())
    v[0:9] = [float(M[r, c]) for c in range(3) for r in range(3)]
    cmd.set_view(v)


def identity_view(cmd) -> None:
    v = list(cmd.get_view())
    v[0:9] = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
    cmd.set_view(v)


def rotation_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector a onto unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-8:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def transform_object(cmd, obj: str, R: np.ndarray, pivot: np.ndarray, shift: np.ndarray) -> None:
    xyz = coords(cmd, obj)
    cmd.load_coords(((xyz - pivot) @ R.T + pivot + shift).tolist(), obj)


class Annotations:
    """Text that is drawn later by matplotlib (editable, true point sizes, collision-free).

    Scenes register 3-D anchors here; ``save`` projects them through the final camera
    into image pixels and writes ``<png>.labels.json`` next to the render."""

    def __init__(self):
        self.items: list[dict] = []
        self.groups: dict[str, np.ndarray] = {}
        self.dark = False            # dark background: labels get dark halos

    def add(self, xyz, text: str, color: str = "#1a1a1a", kind: str = "res", group: str = "",
            layout: str = "free", size: float = 6.0, weight: str = "normal", side: str = "auto",
            box: bool = False):
        self.items.append(dict(xyz=[float(v) for v in xyz], text=text, color=color, kind=kind,
                               group=group, layout=layout, size=size, weight=weight, side=side,
                               box=box))

    def extent(self, group: str, X: np.ndarray):
        """Atoms whose projected bounding box the side-column layout should clear."""
        if len(X):
            self.groups[group] = np.asarray(X, float)


def project(cmd, X: np.ndarray, width: int, height: int) -> np.ndarray:
    """Model coordinates -> image pixels (x right, y down) for the current view.
    Verified against ray-traced marker spheres in orthoscopic and perspective mode."""
    v = np.asarray(cmd.get_view(), float)
    M = v[0:9].reshape(3, 3).T
    pc = (np.atleast_2d(X) - v[12:15]) @ M.T + v[9:12]
    t = np.tan(np.radians(cmd.get_setting_float("field_of_view") / 2))
    h = (-v[11] * t) * np.ones(len(pc)) if cmd.get_setting_int("orthoscopic") else -pc[:, 2] * t
    x = width / 2 + pc[:, 0] / (h * width / height) * width / 2
    y = height / 2 - pc[:, 1] / h * height / 2
    return np.c_[x, y]


def cgo_polyline(cmd, name: str, pts: np.ndarray, color="#1a1a1a", width=3.0, closed=True) -> None:
    from pymol import cgo

    c = rgb(color)
    obj = [cgo.LINEWIDTH, float(width), cgo.BEGIN, cgo.LINE_LOOP if closed else cgo.LINE_STRIP,
           cgo.COLOR, *c]
    for p in pts:
        obj += [cgo.VERTEX, float(p[0]), float(p[1]), float(p[2])]
    obj.append(cgo.END)
    cmd.load_cgo(obj, name)


def cgo_cylinder_path(cmd, name: str, pts: np.ndarray, radius=0.35, color="#1a1a1a", closed=True):
    """Ray-traced outline (CGO lines are not ray-traced at high resolution)."""
    from pymol import cgo

    c = rgb(color)
    obj = []
    n = len(pts)
    for i in range(n if closed else n - 1):
        a, b = pts[i], pts[(i + 1) % n]
        obj += [cgo.CYLINDER, *map(float, a), *map(float, b), float(radius), *c, *c]
        obj += [cgo.SPHERE, *map(float, a), float(radius)]
    cmd.load_cgo(obj, name)


def convex_hull_2d(xy: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull

    if len(xy) < 3:
        return np.arange(len(xy))
    return ConvexHull(xy).vertices


def smooth_closed(pts: np.ndarray, n: int = 120, pad: float = 1.5) -> np.ndarray:
    """Pad a hull outward from its centroid and resample it as a smooth closed curve."""
    c = pts.mean(0)
    d = pts - c
    pts = c + d * (1 + pad / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9))
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    order = np.argsort(ang)
    pts = pts[order]
    ang = ang[order]
    t = np.linspace(-np.pi, np.pi, n, endpoint=False)
    r = np.linalg.norm(pts[:, :2] - c[:2], axis=1)
    ang_ext = np.concatenate([ang - 2 * np.pi, ang, ang + 2 * np.pi])
    r_ext = np.tile(r, 3)
    rr = np.interp(t, ang_ext, r_ext)
    # light circular smoothing
    k = 5
    rr = np.convolve(np.r_[rr[-k:], rr, rr[:k]], np.ones(2 * k + 1) / (2 * k + 1), "same")[k:-k]
    return np.stack([c[0] + rr * np.cos(t), c[1] + rr * np.sin(t)], 1)


def _hide_overlays(cmd) -> None:
    """Disable CGO overlays, dashes and maps (they must not enter outline/emission passes)."""
    for o in cmd.get_names("objects", enabled_only=1):
        if cmd.get_type(o) in ("object:cgo", "object:measurement", "object:map", "object:ramp",
                               "object:callback"):
            cmd.disable(o)


def _flat(cmd) -> None:
    for k, v in dict(ambient=1.0, direct=0.0, reflect=0.0, specular=0.0, light_count=1,
                     ray_shadows=0, depth_cue=0, ray_trace_mode=0).items():
        cmd.set(k, v)


def _opaque(cmd) -> None:
    cmd.set("transparency", 0.0)
    for o in cmd.get_names("objects"):
        if cmd.get_type(o) == "object:molecule":
            cmd.set("transparency", 0.0, o)
            for k in ("cartoon_transparency", "stick_transparency", "sphere_transparency"):
                cmd.set(k, 0.0, o)
                cmd.set(k, 0.0, f"{o} and all")


def _outline_pass(cmd, pse: str, tmp: Path, which: str, width: int, height: int):
    import matplotlib.image as mimg

    cmd.load(pse)
    _hide_overlays(cmd)
    if which == "surface":
        if not cmd.count_atoms("rep surface"):
            return None
        for rep in ("cartoon", "sticks", "spheres", "lines", "nonbonded", "dots", "labels", "ribbon"):
            cmd.hide(rep)
    else:
        cmd.hide("surface")
        if not cmd.count_atoms("rep cartoon or rep sticks or rep spheres or rep lines or rep ribbon"):
            return None
    _opaque(cmd)
    cmd.bg_color("white")
    cmd.set("ray_trace_mode", 2)
    cmd.set("ray_trace_color", "black")
    cmd.png(str(tmp), width=width, height=height, ray=1)
    return mimg.imread(str(tmp))


def _emission_pass(cmd, pse: str, tmp: Path, glow: list, width: int, height: int):
    """Only glowing atoms lit; everything else black (and still occluding)."""
    import matplotlib.image as mimg

    cmd.load(pse)
    _hide_overlays(cmd)
    cmd.bg_color("black")
    cmd.color("black", "all")
    cmd.set("cartoon_color", "black", "all")
    for o in cmd.get_names("objects"):
        if cmd.get_type(o) == "object:molecule":
            cmd.set("surface_color", "black", o)
    smax = max(g["strength"] for g in glow)
    for i, g in enumerate(glow):
        c = np.array(rgb(g["color"])) * g["strength"] / smax
        cmd.set_color(f"glow{i}", c.tolist())
        cmd.color(f"glow{i}", g["sel"])
        cmd.set("cartoon_color", f"glow{i}", g["sel"])
    _flat(cmd)
    cmd.png(str(tmp), width=width, height=height, ray=1)
    return mimg.imread(str(tmp)), smax


def save(cmd, out: Path, width: int = 2400, height: int = 1800, dpi: int = 600,
         ann: Annotations | None = None, silhouette: float = 0.0, inner: float = 0.0,
         glow: list | None = None, glow_strength: float = 1.0, glow_radius: float = 1.0,
         line_width: float | None = None) -> Path:
    """Ray-trace ``out`` (+ .pse + .labels.json) and composite optional effects.

    silhouette / inner: opacity of outlines from opaque surfaces / from everything
    else (cartoon, sticks) - the latter show through translucent surfaces.
    glow: [{"sel": selection, "color": "#rrggbb", "strength": float}, ...]."""
    import json

    import matplotlib.image as mimg

    from . import post

    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"width": width, "height": height, "items": [], "groups": {},
            "dark": bool(ann.dark) if ann is not None else False}
    if ann is not None:
        if ann.items:
            P = project(cmd, np.array([it["xyz"] for it in ann.items]), width, height)
            for it, (x, y) in zip(ann.items, P):
                meta["items"].append({**{k: v for k, v in it.items() if k != "xyz"},
                                      "x": float(x), "y": float(y)})
        for g, X in ann.groups.items():
            P = project(cmd, X, width, height)
            meta["groups"][g] = [float(P[:, 0].min()), float(P[:, 1].min()),
                                 float(P[:, 0].max()), float(P[:, 1].max())]
    with open(out.with_suffix(".labels.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    cmd.png(str(out), width=width, height=height, dpi=dpi, ray=1)
    pse = str(out.with_suffix(".pse"))
    cmd.save(pse)
    if not (silhouette > 0 or inner > 0 or glow):
        return out
    img = mimg.imread(str(out))
    tmp = out.with_name(out.stem + "_pass.png")
    lw = line_width or max(1.5, width / 900)
    try:
        if glow:
            E, smax = _emission_pass(cmd, pse, tmp, glow, width, height)
            img = post.bloom(img, E, smax, glow_strength, glow_radius)
        for which, a in (("surface", silhouette), ("other", inner)):
            if a > 0:
                o = _outline_pass(cmd, pse, tmp, which, width, height)
                if o is not None:
                    img = post.apply_lines(img, post.line_mask(o, lw), a)
    finally:
        tmp.unlink(missing_ok=True)
        cmd.load(pse)                     # leave the session as rendered
    mimg.imsave(str(out), np.clip(img[..., :3], 0, 1), dpi=dpi)
    return out
