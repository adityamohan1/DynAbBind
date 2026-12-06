"""Interaction energies.

1. Pairwise residue decomposition (antibody residue × antigen residue):
   Lennard-Jones + Coulomb from the simulation force field's own parameters,
   with a distance-dependent dielectric ε = 4r (default) to approximate
   solvent screening. This is an *interaction energy*, not a binding free
   energy; use it to rank residues, not as ΔG.

2. Single-trajectory MM/GBSA (OpenMM GBn2 implicit solvent, no salt screening
   -- OpenMM's ForceField route does not expose it -- plus the ACE non-polar term): ΔG ≈ <E_complex − E_antibody − E_antigen>,
   no conformational entropy. Useful for comparing variants of one complex.
"""
from __future__ import annotations

import logging

import mdtraj as md
import numpy as np
import pandas as pd
from scipy import sparse

from .geometry import candidate_residue_pairs, distances
from .traj import System

log = logging.getLogger(__name__)

COULOMB = 138.935458  # kJ mol^-1 nm e^-2
KJ2KCAL = 1.0 / 4.184


def _openmm_topology(sysm: System, cfg):
    from openmm import app

    pdb = cfg.path("prep", "complex_H.pdb")
    if pdb.exists() and not cfg["analysis"].get("external"):
        return app.PDBFile(str(pdb)).topology
    return sysm.top.to_openmm()


def nonbonded_params(sysm: System, cfg):
    import openmm as mm
    from openmm import app, unit

    top = _openmm_topology(sysm, cfg)
    ff = app.ForceField(*[f for f in cfg["md"]["forcefield"] if "tip" not in f and "opc" not in f
                          and "spc" not in f])
    system = ff.createSystem(top, nonbondedMethod=app.NoCutoff, constraints=None)
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    q = np.zeros(system.getNumParticles())
    sig = np.zeros_like(q)
    eps = np.zeros_like(q)
    for i in range(system.getNumParticles()):
        c, s, e = nb.getParticleParameters(i)
        q[i] = c.value_in_unit(unit.elementary_charge)
        sig[i] = s.value_in_unit(unit.nanometer)
        eps[i] = e.value_in_unit(unit.kilojoule_per_mole)
    return q, sig, eps


def pairwise_energy(sysm: System, trajs: dict, cfg) -> pd.DataFrame:
    an = cfg["analysis"]
    try:
        q, sig, eps = nonbonded_params(sysm, cfg)
    except Exception as exc:  # e.g. external topology with non-standard names
        log.warning("Energy decomposition skipped (force field assignment failed: %s)", exc)
        return pd.DataFrame()
    top = sysm.top
    rp = candidate_residue_pairs(list(trajs.values()), top, sysm.ab_atoms, sysm.ag_atoms,
                                 an["energy_cutoff_A"] / 10.0, max_frames=30)
    if not len(rp):
        return pd.DataFrame()
    res_atoms = {r.index: np.array([a.index for a in r.atoms]) for r in top.residues}
    ai, aj, owner = [], [], []
    for k, (a, b) in enumerate(rp):
        ii, jj = np.meshgrid(res_atoms[a], res_atoms[b], indexing="ij")
        ai.append(ii.ravel())
        aj.append(jj.ravel())
        owner.append(np.full(ii.size, k))
    ai, aj, owner = map(np.concatenate, (ai, aj, owner))
    qq = q[ai] * q[aj]
    s_ij = 0.5 * (sig[ai] + sig[aj])
    e_ij = np.sqrt(eps[ai] * eps[aj])
    diel = an["energy_dielectric"]
    rcut = an["energy_cutoff_A"] / 10.0

    rows = []
    for rep, t in trajs.items():
        tt = t[:: max(1, int(an["energy_stride"]))]
        lj_acc = np.zeros((tt.n_frames, len(rp)))
        el_acc = np.zeros_like(lj_acc)
        chunk = 20000
        for s in range(0, len(ai), chunk):
            sl = slice(s, s + chunk)
            r = distances(tt, np.stack([ai[sl], aj[sl]], 1)).astype(np.float64)
            r = np.maximum(r, 0.1)
            inside = r <= rcut
            sr6 = (s_ij[sl] / r) ** 6
            lj = 4 * e_ij[sl] * (sr6 * sr6 - sr6) * inside
            if diel == "distance":
                el = COULOMB * qq[sl] / (4.0 * r * r) * inside
            else:
                el = COULOMB * qq[sl] / (float(diel) * r) * inside
            o = owner[sl]
            ind = sparse.csr_matrix((np.ones(len(o)), (np.arange(len(o)), o)),
                                    shape=(len(o), len(rp)))
            lj_acc += np.asarray(ind.T.dot(lj.T).T)
            el_acc += np.asarray(ind.T.dot(el.T).T)
        for k, (a, b) in enumerate(rp):
            rows.append({"replica": rep, "res_ab": int(a), "res_ag": int(b),
                         "e_vdw": KJ2KCAL * lj_acc[:, k].mean(),
                         "e_elec": KJ2KCAL * el_acc[:, k].mean()})
    df = pd.DataFrame(rows)
    df["e_total"] = df.e_vdw + df.e_elec
    return df


def per_residue_energy(pair_e: pd.DataFrame) -> pd.DataFrame:
    if pair_e.empty:
        return pd.DataFrame(columns=["replica", "res_index", "e_vdw", "e_elec", "e_total"])
    cols = ["e_vdw", "e_elec", "e_total"]
    a = pair_e.groupby(["replica", "res_ab"])[cols].sum().reset_index().rename(columns={"res_ab": "res_index"})
    b = pair_e.groupby(["replica", "res_ag"])[cols].sum().reset_index().rename(columns={"res_ag": "res_index"})
    return pd.concat([a, b], ignore_index=True)


def mmgbsa(sysm: System, trajs: dict, cfg) -> pd.DataFrame:
    import openmm as mm
    from openmm import app, unit

    an = cfg["analysis"]
    try:
        top = _openmm_topology(sysm, cfg)
        prot_ff = [f for f in cfg["md"]["forcefield"] if "/" not in f or f.startswith("amber14/protein")]
        ff = app.ForceField(*(prot_ff or ["amber14-all.xml"]), "implicit/gbn2.xml")
    except Exception as exc:
        log.warning("MM/GBSA skipped: %s", exc)
        return pd.DataFrame()

    def subsystem(keep_atoms):
        keep = set(keep_atoms.tolist())
        modeller = app.Modeller(top, [mm.Vec3(0, 0, 0)] * top.getNumAtoms())
        modeller.delete([a for a in modeller.topology.atoms() if a.index not in keep])
        s = ff.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff, constraints=None,
                            soluteDielectric=1.0, solventDielectric=78.5)
        ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
        return ctx, np.array(sorted(keep))

    try:
        parts = {"complex": subsystem(np.arange(top.getNumAtoms())),
                 "antibody": subsystem(sysm.ab_atoms), "antigen": subsystem(sysm.ag_atoms)}
    except Exception as exc:
        log.warning("MM/GBSA skipped (system build failed): %s", exc)
        return pd.DataFrame()
    rows = []
    for rep, t in trajs.items():
        tt = t[:: max(1, int(an["mmgbsa_stride"]))]
        for f in range(tt.n_frames):
            e = {}
            for name, (ctx, idx) in parts.items():
                ctx.setPositions(tt.xyz[f, idx])
                e[name] = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
                    unit.kilocalorie_per_mole)
            rows.append({"replica": rep, "time_ns": float(tt.time[f] / 1000.0),
                         "dG_mmgbsa_kcal": e["complex"] - e["antibody"] - e["antigen"]})
    return pd.DataFrame(rows)
