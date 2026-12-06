"""Typed non-covalent interactions across the antibody–antigen interface
(geometric criteria re-implemented from getcontacts, using mdtraj + numpy).

Types (getcontacts codes)
-------------------------
sb    salt bridge            anion O (Asp/Glu) – cation N (Lys NZ, Arg NH1/NH2/NE, His+) <= 4.0 Å
hbbb  H-bond bb–bb           D···A <= 3.5 Å and D–H···A deviates <= 70° from linear
hbsb  H-bond side chain–bb
hbss  H-bond side chain–side chain
pc    pi–cation              cation – ring centroid <= 6.0 Å, angle to ring normal <= 60°
ps    pi-stacking            centroids <= 7.0 Å, normals <= 30°, psi <= 45°
ts    T-stacking             centroids <= 5.0 Å, |normals - 90°| <= 30°, psi <= 45°
hp    hydrophobic            C atoms bonded only to C/H in ALA PHE GLY ILE LEU PRO VAL TRP (+MET),
                             d <= 2·1.7 + 0.5 Å
vdw   van der Waals          heavy atoms d <= r_i + r_j + 0.5 Å (Bondi radii)
wb    water bridge           one water O within 3.5 Å of a polar atom on each side
                             (only when full-system frames were written)

Differences from getcontacts (deliberate): acceptor N atoms must carry no
hydrogen; His counts as a cation only when doubly protonated (HIP); Arg NE is
a salt-bridge cation; the ring centroid uses all ring atoms.
"""
from __future__ import annotations

import logging
from collections import defaultdict

import mdtraj as md
import numpy as np
import pandas as pd

from .geometry import acute_angle_deg, candidate_atom_pairs, distances, ring_geometry
from .traj import System

log = logging.getLogger(__name__)

ITYPES = ["sb", "hbss", "hbsb", "hbbb", "pc", "ps", "ts", "hp", "wb", "vdw"]
ITYPE_LABEL = {
    "sb": "Salt bridge", "hbss": "H-bond (sc–sc)", "hbsb": "H-bond (sc–bb)",
    "hbbb": "H-bond (bb–bb)", "pc": "π–cation", "ps": "π-stacking", "ts": "T-stacking",
    "hp": "Hydrophobic", "wb": "Water bridge", "vdw": "van der Waals",
    "hb": "H-bond", "pi": "π interactions",
}
# collapsed families used in figures
FAMILY = {"sb": "sb", "hbss": "hb", "hbsb": "hb", "hbbb": "hb", "pc": "pi", "ps": "pi",
          "ts": "pi", "hp": "hp", "wb": "wb", "vdw": "vdw"}
FAMILY_ORDER = ["sb", "hb", "pi", "hp", "wb", "vdw"]

BONDI = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90}
BACKBONE_POLAR = {"N", "O", "OXT", "OT1", "OT2"}
RINGS = {
    "PHE": (("CG", "CE1", "CE2"), ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")),
    "TYR": (("CG", "CE1", "CE2"), ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")),
    "TRP": (("CD2", "CZ2", "CZ3"), ("CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2")),
    "HIS": (("CG", "CE1", "CD2"), ("CG", "ND1", "CD2", "CE1", "NE2")),
}
ANIONS = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
CATIONS = {"LYS": ("NZ",), "ARG": ("NH1", "NH2", "NE")}
PC_CATIONS = {"LYS": ("NZ",), "ARG": ("NH1", "NH2")}
HP_RESN = {"ALA", "PHE", "GLY", "ILE", "LEU", "PRO", "VAL", "TRP", "MET"}
HIS_NAMES = {"HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP"}


# ------------------------------------------------------------------------------
# atom typing (once per topology)
# ------------------------------------------------------------------------------
class AtomTypes:
    def __init__(self, sysm: System):
        top = sysm.top
        self.top = top
        n = top.n_atoms
        self.side = np.full(n, -1)
        self.side[sysm.ab_atoms] = 0
        self.side[sysm.ag_atoms] = 1
        self.res_of = np.array([a.residue.index for a in top.atoms])
        elem = np.array([a.element.symbol.upper() if a.element else "X" for a in top.atoms])
        self.elem = elem
        self.has_h = bool((elem == "H").any())

        neighbours = defaultdict(set)
        if top.n_bonds:
            for a, b in top.bonds:
                neighbours[a.index].add(b.index)
                neighbours[b.index].add(a.index)
        else:  # bond-less topology: infer from the reference geometry
            from scipy.spatial import cKDTree

            tree = cKDTree(sysm.ref.xyz[0])
            for i, j in tree.query_pairs(0.19):
                if elem[i] == "H" or elem[j] == "H":
                    if np.linalg.norm(sysm.ref.xyz[0, i] - sysm.ref.xyz[0, j]) > 0.125:
                        continue
                neighbours[i].add(j)
                neighbours[j].add(i)
        self.neighbours = neighbours

        donors_h = []          # (D, H)
        acceptors = []
        anions, cations, pc_cations, hp, heavy = [], [], [], [], []
        for res in top.residues:
            names = {a.name: a.index for a in res.atoms}
            rn = res.name
            hip = rn in HIS_NAMES and "HD1" in names and "HE2" in names
            for nm, idx in names.items():
                e = elem[idx]
                if e == "H":
                    continue
                heavy.append(idx)
                hs = [j for j in neighbours[idx] if elem[j] == "H"]
                if e in ("N", "O"):
                    for h in hs:
                        donors_h.append((idx, h))
                if e == "O" or (e == "N" and rn in HIS_NAMES and nm in ("ND1", "NE2") and not hs
                                and self.has_h):
                    acceptors.append(idx)
            for nm in ANIONS.get(rn, ()):
                if nm in names:
                    anions.append(names[nm])
            for nm in CATIONS.get(rn, ()):
                if nm in names:
                    cations.append(names[nm])
            for nm in PC_CATIONS.get(rn, ()):
                if nm in names:
                    pc_cations.append(names[nm])
            if hip:
                for nm in ("ND1", "NE2"):
                    cations.append(names[nm])
                    pc_cations.append(names[nm])
            if rn in HP_RESN:
                for nm, idx in names.items():
                    if elem[idx] == "C" and all(elem[j] in ("C", "H") for j in neighbours[idx]):
                        hp.append(idx)
        self.donors_h = np.array(donors_h, dtype=int).reshape(-1, 2)
        self.acceptors = np.array(sorted(acceptors), dtype=int)
        self.anions = np.array(anions, dtype=int)
        self.cations = np.array(cations, dtype=int)
        self.pc_cations = np.array(pc_cations, dtype=int)
        self.hp = np.array(hp, dtype=int)
        self.heavy = np.array(sorted(heavy), dtype=int)
        self.radius = np.array([BONDI.get(e, 1.7) for e in elem]) / 10.0  # nm

        rings = []
        for res in top.residues:
            if res.name in RINGS or (res.name in HIS_NAMES):
                key = "HIS" if res.name in HIS_NAMES else res.name
                nrm, ring = RINGS[key]
                names = {a.name: a.index for a in res.atoms}
                if all(x in names for x in nrm) and all(x in names for x in ring):
                    rings.append((res.index, [names[x] for x in nrm], [names[x] for x in ring]))
        self.ring_res = np.array([r[0] for r in rings], dtype=int)
        self.ring_normal = np.array([r[1] for r in rings], dtype=int).reshape(-1, 3)
        self.ring_atoms = [np.array(r[2]) for r in rings]
        self.ring_side = self.side[self.ring_normal[:, 0]] if len(rings) else np.array([], int)
        if not self.has_h:
            log.warning("Topology has no hydrogens: H-bonds use the D···A distance only.")

    def sel(self, atoms, side):
        atoms = np.asarray(atoms, dtype=int)
        return atoms[self.side[atoms] == side] if len(atoms) else atoms

    def is_bb(self, idx):
        return self.top.atom(int(idx)).name in BACKBONE_POLAR


# ------------------------------------------------------------------------------
# result container
# ------------------------------------------------------------------------------
class Hits:
    """Per replica and type: atom-level keys and frame masks."""

    def __init__(self):
        self.data = defaultdict(dict)  # itype -> {(a1, a2): bool[F]}  (a1 antibody side)

    def add(self, itype, a_ab, a_ag, mask):
        key = (int(a_ab), int(a_ag))
        d = self.data[itype]
        d[key] = d[key] | mask if key in d else mask.copy()

    def add_many(self, itype, pairs_ab_ag, masks):
        for (a, b), m in zip(pairs_ab_ag, masks.T):
            if m.any():
                self.add(itype, a, b, m)


def _orient(pairs, side):
    """Return pairs with the antibody atom first."""
    p = np.asarray(pairs)
    flip = side[p[:, 0]] == 1
    p = p.copy()
    p[flip] = p[flip][:, ::-1]
    return p


def _hbonds(at: AtomTypes, trajs, t, hits: Hits, crit):
    dcut = crit["hbond_dist_A"] / 10.0
    amin = np.radians(180.0 - crit["hbond_angle_deg"])
    donors = np.unique(at.donors_h[:, 0]) if len(at.donors_h) else np.array([], int)
    if not at.has_h:
        donors = at.heavy[np.isin(at.elem[at.heavy], ["N", "O"])]
    for s in (0, 1):
        da = candidate_atom_pairs(trajs, at.sel(donors, s), at.sel(at.acceptors, 1 - s), dcut + 0.1)
        if not len(da):
            continue
        d = distances(t, da)
        close = d <= dcut
        if at.has_h:
            h_of = defaultdict(list)
            for D, H in at.donors_h:
                h_of[D].append(H)
            trip, owner = [], []
            for k, (D, A) in enumerate(da):
                for H in h_of[D]:
                    trip.append((D, H, A))
                    owner.append(k)
            ang = md.compute_angles(t, np.array(trip), periodic=False)
            ok = np.zeros_like(close)
            owner = np.array(owner)
            good = ang >= amin
            for col in range(good.shape[1]):
                ok[:, owner[col]] |= good[:, col]
            mask = close & ok
        else:
            mask = close
        for (D, A), m in zip(da, mask.T):
            if not m.any():
                continue
            bb = int(at.is_bb(D)) + int(at.is_bb(A))
            itype = {2: "hbbb", 1: "hbsb", 0: "hbss"}[bb]
            a_ab, a_ag = (D, A) if s == 0 else (A, D)
            hits.add(itype, a_ab, a_ag, m)


def _salt_bridges(at, trajs, t, hits, crit):
    cut = crit["sb_dist_A"] / 10.0
    for s in (0, 1):
        p = candidate_atom_pairs(trajs, at.sel(at.anions, s), at.sel(at.cations, 1 - s), cut + 0.1)
        if len(p):
            hits.add_many("sb", _orient(p, at.side), distances(t, p) <= cut)


def _hydrophobic(at, trajs, t, hits, crit):
    cut = (2 * 1.7 + crit["vdw_epsilon_A"]) / 10.0
    p = candidate_atom_pairs(trajs, at.sel(at.hp, 0), at.sel(at.hp, 1), cut + 0.1)
    if len(p):
        hits.add_many("hp", p, distances(t, p) <= cut)


def _vdw(at, trajs, t, hits, crit):
    eps = crit["vdw_epsilon_A"] / 10.0
    p = candidate_atom_pairs(trajs, at.sel(at.heavy, 0), at.sel(at.heavy, 1), 0.42)
    if len(p):
        cut = at.radius[p[:, 0]] + at.radius[p[:, 1]] + eps
        hits.add_many("vdw", p, distances(t, p) <= cut[None, :])


def _aromatic(at, trajs, t, hits, crit):
    if not len(at.ring_res):
        return
    cent, nrm = ring_geometry(t, at.ring_normal, at.ring_atoms)
    first_atom = at.ring_normal[:, 0]
    # pi-cation
    for s in (0, 1):
        cats = at.sel(at.pc_cations, 1 - s)
        rings = np.where(at.ring_side == s)[0]
        if not len(cats) or not len(rings):
            continue
        xyz_c = t.xyz[:, cats]                                    # F,C,3
        for r in rings:
            v = xyz_c - cent[:, r][:, None, :]                    # F,C,3
            d = np.linalg.norm(v, axis=-1)
            ang = acute_angle_deg(v, np.broadcast_to(nrm[:, r][:, None, :], v.shape))
            m = (d <= crit["pc_dist_A"] / 10.0) & (ang <= crit["pc_angle_deg"])
            for k in np.where(m.any(0))[0]:
                a_ring, a_cat = first_atom[r], cats[k]
                pair = (a_ring, a_cat) if s == 0 else (a_cat, a_ring)
                hits.add("pc", pair[0], pair[1], m[:, k])
    # stacking
    r_ab = np.where(at.ring_side == 0)[0]
    r_ag = np.where(at.ring_side == 1)[0]
    for i in r_ab:
        for j in r_ag:
            v = cent[:, j] - cent[:, i]
            d = np.linalg.norm(v, axis=-1)
            if d.min() > crit["ps_dist_A"] / 10.0:
                continue
            nn = acute_angle_deg(nrm[:, i], nrm[:, j])
            psi = np.minimum(acute_angle_deg(nrm[:, i], v), acute_angle_deg(nrm[:, j], v))
            ps = (d <= crit["ps_dist_A"] / 10.0) & (nn <= crit["ps_angle_deg"]) & (psi <= crit["ps_psi_deg"])
            ts = (d <= crit["ts_dist_A"] / 10.0) & (np.abs(nn - 90) <= crit["ts_angle_deg"]) & \
                 (psi <= crit["ts_psi_deg"])
            if ps.any():
                hits.add("ps", first_atom[i], first_atom[j], ps)
            if ts.any():
                hits.add("ts", first_atom[i], first_atom[j], ts)


def water_bridges(at: AtomTypes, sysm: System, tfull: md.Trajectory, crit, n_frames_prot: int,
                  hits: Hits):
    """Single-water bridges from full-system frames. Masks are mapped onto the
    nearest protein-trajectory frames by time so all types share one time axis."""
    cut = crit["water_bridge_dist_A"] / 10.0
    wat_o = tfull.topology.select("water and element O")
    polar = at.heavy[np.isin(at.elem[at.heavy], ["N", "O"])]
    pab, pag = at.sel(polar, 0), at.sel(polar, 1)
    per_pair = defaultdict(lambda: np.zeros(tfull.n_frames, bool))
    for f in range(tfull.n_frames):
        fr = tfull[f]
        w_ab = set(md.compute_neighbors(fr, cut, pab, haystack_indices=wat_o)[0].tolist())
        w_ag = set(md.compute_neighbors(fr, cut, pag, haystack_indices=wat_o)[0].tolist())
        bridging = np.array(sorted(w_ab & w_ag), dtype=int)
        if not len(bridging):
            continue
        for w in bridging:
            n_ab = md.compute_neighbors(fr, cut, np.array([w]), haystack_indices=pab)[0]
            n_ag = md.compute_neighbors(fr, cut, np.array([w]), haystack_indices=pag)[0]
            for a in n_ab:
                for b in n_ag:
                    per_pair[(int(a), int(b))][f] = True
    return per_pair


def compute_interactions(sysm: System, trajs: dict, cfg, full_trajs: dict | None = None):
    """Returns (atom_df, residue_masks).

    atom_df: replica, itype, atom_ab, atom_ag, res_ab, res_ag, freq
    residue_masks: {replica: {itype: (res_pairs (P,2), bool (F,P))}}
    """
    crit = cfg["analysis"]["interactions"]
    at = AtomTypes(sysm)
    tl = list(trajs.values())
    rows, res_masks = [], {}
    for rep, t in trajs.items():
        hits = Hits()
        _salt_bridges(at, tl, t, hits, crit)
        _hbonds(at, tl, t, hits, crit)
        _aromatic(at, tl, t, hits, crit)
        _hydrophobic(at, tl, t, hits, crit)
        _vdw(at, tl, t, hits, crit)
        if full_trajs and rep in full_trajs:
            tf = full_trajs[rep]
            pp = water_bridges(at, sysm, tf, crit, t.n_frames, hits)
            # map full-system frame times onto protein frames (nearest earlier frame)
            idx = np.searchsorted(tf.time, t.time, side="right") - 1
            valid = idx >= 0
            for (a, b), m in pp.items():
                mm = np.zeros(t.n_frames, bool)
                mm[valid] = m[idx[valid]]
                if mm.any():
                    hits.add("wb", a, b, mm)
        res_masks[rep] = {}
        for itype, d in hits.data.items():
            per_res = {}
            for (a, b), m in d.items():
                ra, rb = int(at.res_of[a]), int(at.res_of[b])
                if itype != "vdw":
                    rows.append({"replica": rep, "itype": itype, "atom_ab": a, "atom_ag": b,
                                 "res_ab": ra, "res_ag": rb, "freq": float(m.mean())})
                per_res[(ra, rb)] = per_res[(ra, rb)] | m if (ra, rb) in per_res else m.copy()
            keys = sorted(per_res)
            res_masks[rep][itype] = (np.array(keys, dtype=int).reshape(-1, 2),
                                     np.stack([per_res[k] for k in keys], 1) if keys
                                     else np.zeros((t.n_frames, 0), bool))
        log.info("%s: %s", rep, {k: v[0].shape[0] for k, v in res_masks[rep].items()})
    atom_df = pd.DataFrame(rows, columns=["replica", "itype", "atom_ab", "atom_ag",
                                          "res_ab", "res_ag", "freq"])
    if len(atom_df):
        names = {a.index: a.name for a in sysm.top.atoms}
        atom_df["name_ab"] = atom_df.atom_ab.map(names)
        atom_df["name_ag"] = atom_df.atom_ag.map(names)
    return atom_df, res_masks


def residue_pair_table(res_masks: dict) -> pd.DataFrame:
    """Frequency per (replica, res_ab, res_ag, itype) plus family-level rows."""
    rows = []
    for rep, d in res_masks.items():
        fam = defaultdict(dict)
        for itype, (pairs, m) in d.items():
            for (a, b), col in zip(pairs, m.T):
                rows.append({"replica": rep, "res_ab": a, "res_ag": b, "itype": itype,
                             "freq": float(col.mean())})
                f = FAMILY[itype]
                fam[f][(a, b)] = fam[f][(a, b)] | col if (a, b) in fam[f] else col
        for f, dd in fam.items():
            for (a, b), col in dd.items():
                rows.append({"replica": rep, "res_ab": a, "res_ag": b, "itype": f"fam_{f}",
                             "freq": float(col.mean())})
    return pd.DataFrame(rows)


def residue_occupancy(res_masks: dict) -> pd.DataFrame:
    """Per residue, per family: fraction of frames with >= 1 interaction of that family."""
    rows = []
    for rep, d in res_masks.items():
        acc = defaultdict(lambda: None)
        for itype, (pairs, m) in d.items():
            f = FAMILY[itype]
            for col_i, (a, b) in enumerate(pairs):
                for r in (a, b):
                    key = (int(r), f)
                    acc[key] = m[:, col_i] if acc[key] is None else (acc[key] | m[:, col_i])
        for (r, f), col in acc.items():
            rows.append({"replica": rep, "res_index": r, "family": f, "occupancy": float(col.mean())})
    return pd.DataFrame(rows)


def dominant_family(pair_table: pd.DataFrame) -> pd.DataFrame:
    """Most specific family with mean freq >= 0.1 for each residue pair
    (priority sb > hb > pi > hp > wb > vdw)."""
    fam = pair_table[pair_table.itype.str.startswith("fam_")].copy()
    fam["family"] = fam.itype.str[4:]
    m = fam.groupby(["res_ab", "res_ag", "family"]).freq.mean().unstack(fill_value=0.0)
    out = []
    for (a, b), row in m.iterrows():
        dom = next((f for f in FAMILY_ORDER if row.get(f, 0) >= 0.1), None)
        if dom is None:
            dom = max(row.index, key=lambda f: row[f])
        out.append({"res_ab": a, "res_ag": b, "dominant": dom, "dominant_freq": float(row[dom])})
    return pd.DataFrame(out)
