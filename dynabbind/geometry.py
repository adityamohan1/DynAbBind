"""Shared geometry helpers (neighbour search over sampled frames, chunked distances)."""
from __future__ import annotations

import mdtraj as md
import numpy as np
from scipy.spatial import cKDTree


def sample_frames(n_frames: int, max_frames: int = 60) -> np.ndarray:
    if n_frames <= max_frames:
        return np.arange(n_frames)
    return np.unique(np.linspace(0, n_frames - 1, max_frames).astype(int))


def candidate_atom_pairs(trajs, idx_a: np.ndarray, idx_b: np.ndarray, cutoff_nm: float,
                         max_frames: int = 60) -> np.ndarray:
    """Atom pairs (a in idx_a, b in idx_b) within cutoff in any sampled frame of any
    trajectory. Returns (N, 2) array of global atom indices."""
    idx_a = np.asarray(idx_a)
    idx_b = np.asarray(idx_b)
    if len(idx_a) == 0 or len(idx_b) == 0:
        return np.zeros((0, 2), dtype=int)
    found = set()
    for t in trajs:
        for f in sample_frames(t.n_frames, max_frames):
            ta = cKDTree(t.xyz[f, idx_a])
            tb = cKDTree(t.xyz[f, idx_b])
            for i, js in enumerate(ta.query_ball_tree(tb, cutoff_nm)):
                for j in js:
                    found.add((int(idx_a[i]), int(idx_b[j])))
    if not found:
        return np.zeros((0, 2), dtype=int)
    return np.array(sorted(found), dtype=int)


def candidate_residue_pairs(trajs, top: md.Topology, atoms_a, atoms_b, cutoff_nm: float,
                            max_frames: int = 60) -> np.ndarray:
    ap = candidate_atom_pairs(trajs, atoms_a, atoms_b, cutoff_nm, max_frames)
    if len(ap) == 0:
        return np.zeros((0, 2), dtype=int)
    res_of = np.array([a.residue.index for a in top.atoms])
    rp = np.unique(np.stack([res_of[ap[:, 0]], res_of[ap[:, 1]]], axis=1), axis=0)
    return rp


def distances(traj: md.Trajectory, pairs: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Chunked md.compute_distances (nm), non-periodic (complex is re-assembled)."""
    if len(pairs) == 0:
        return np.zeros((traj.n_frames, 0), dtype=np.float32)
    out = np.empty((traj.n_frames, len(pairs)), dtype=np.float32)
    for s in range(0, len(pairs), chunk):
        out[:, s:s + chunk] = md.compute_distances(traj, pairs[s:s + chunk], periodic=False)
    return out


def ring_geometry(traj: md.Trajectory, normal_atoms: np.ndarray, ring_atoms: list[np.ndarray]):
    """Centroids (F,R,3) and unit normals (F,R,3) for R rings.

    normal_atoms : (R,3) atom triples spanning the ring plane (getcontacts convention)
    ring_atoms   : list of R arrays of ring atom indices (for the centroid)
    """
    xyz = traj.xyz
    cent = np.stack([xyz[:, r].mean(1) for r in ring_atoms], axis=1)
    p0, p1, p2 = (xyz[:, normal_atoms[:, k]] for k in range(3))
    n = np.cross(p1 - p0, p2 - p0)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return cent, n


def acute_angle_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angle in [0, 90] between (unsigned) direction vectors along the last axis."""
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    cos = np.abs((u * v).sum(-1)) / (nu * nv + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))
