"""Explicit-solvent MD with OpenMM (stage 2).

Protocol (per replica, independent velocities/seeds):
  1. restrained minimisation (heavy atoms, k = restraint_k_kj)
  2. NVT heating 50 K -> T in 10 steps, restrained
  3. NVT equilibration at T, restrained
  4. NPT equilibration, restraints released in 5 stages (k, k/2, k/4, k/10, 0)
  5. NPT production in restartable chunks; protein-only XTC + optional full-system XTC

State is stored as portable XML (not platform-specific checkpoints), so a job
killed on one GPU type can resume on another. Re-running the stage skips any
completed chunk.
"""
from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path

import numpy as np

from .config import Config, read_json, write_json

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------
def _platform(name: str):
    import openmm as mm

    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    order = [name] if name != "auto" else ["CUDA", "OpenCL", "CPU"]
    for n in order:
        if n in names:
            return mm.Platform.getPlatformByName(n)
    raise RuntimeError(f"No usable OpenMM platform from {order}; available {names}")


def _platform_props(platform, precision: str) -> dict:
    if platform.getName() in ("CUDA", "OpenCL"):
        return {"Precision": precision}
    return {}


class ProteinXTCReporter:
    """Writes a subset of atoms to XTC without wrapping (molecules stay whole and
    the complex stays together in unwrapped coordinates)."""

    def __init__(self, path: Path, interval: int, atom_indices: np.ndarray):
        from mdtraj.formats import XTCTrajectoryFile

        self._fh = XTCTrajectoryFile(str(path), "w")
        self._interval = interval
        self._idx = np.asarray(atom_indices)

    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return {"steps": steps, "periodic": False, "include": ["positions"]}

    def report(self, simulation, state):
        from openmm import unit

        xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[self._idx]
        box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
        self._fh.write(xyz[None].astype(np.float32),
                       time=np.array([state.getTime().value_in_unit(unit.picosecond)]),
                       step=np.array([simulation.currentStep]),
                       box=box[None].astype(np.float32))

    def close(self):
        self._fh.close()


def _legacy_reporter_api():
    """OpenMM < 8.1 expects a tuple from describeNextReport."""
    import openmm

    major, minor = (int(x) for x in openmm.__version__.split(".")[:2])
    return (major, minor) < (8, 1)


def _make_reporter(path, interval, idx):
    rep = ProteinXTCReporter(path, interval, idx)
    if _legacy_reporter_api():
        rep.describeNextReport = lambda sim: (  # type: ignore[assignment]
            interval - sim.currentStep % interval, True, False, False, False, False)
    return rep


# ------------------------------------------------------------------------------
# system building (once per project)
# ------------------------------------------------------------------------------
def _write_atomic(path: Path, write) -> None:
    """Write via a temp file and rename, so a concurrent reader sees either the
    old file or the new one - never a half-written one."""
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "w") as fh:
            write(fh)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _claim_build(sys_xml: Path, start_pdb: Path, timeout_s: float = 3600.0,
                 stale_s: float = 7200.0) -> bool:
    """Decide whether THIS process builds the solvated system.

    Every replica of a system is a separate Slurm array task running this same
    code, and they must all share one solvated system - they are meant to
    differ by velocity seed alone. Unserialised, several of them solvate at
    once and overwrite each other, and a reader gets a PDB with null bytes in
    the coordinate columns (or, worse, an intact PDB paired with another
    process's system.xml, where an ion sits at a water's index).

    Returns True to build, False once another task has finished building.
    """
    lock = sys_xml.parent / ".build_system.lock"
    deadline = time.time() + timeout_s
    while True:
        if sys_xml.exists() and start_pdb.exists():
            return False
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid {os.getpid()} at {time.time():.0f}\n".encode())
            os.close(fd)
            return True
        except FileExistsError:
            pass
        try:                      # a task killed mid-build leaves the lock behind
            if time.time() - lock.stat().st_mtime > stale_s:
                log.warning("Removing a stale build lock (%s)", lock)
                lock.unlink(missing_ok=True)
                continue
        except FileNotFoundError:
            continue              # holder released it; loop and re-test
        if time.time() > deadline:
            raise RuntimeError(
                f"Waited {timeout_s/60:.0f} min for another replica to build the "
                f"solvated system and it never appeared. If no sibling job is "
                f"running, delete {lock} and resubmit."
            )
        time.sleep(5.0)


def build_system(cfg: Config):
    sys_xml = cfg.path("md", "system.xml")
    start_pdb = cfg.path("md", "solvated.pdb")
    if sys_xml.exists() and start_pdb.exists():
        log.info("Re-using solvated system %s", sys_xml)
        return
    if not _claim_build(sys_xml, start_pdb):
        log.info("Another replica built the solvated system; re-using %s", sys_xml)
        return
    lock = sys_xml.parent / ".build_system.lock"
    try:
        _build_system_locked(cfg, sys_xml, start_pdb)
    finally:
        lock.unlink(missing_ok=True)


def _build_system_locked(cfg: Config, sys_xml: Path, start_pdb: Path):
    import openmm as mm
    from openmm import app, unit

    md = cfg["md"]
    pdb = app.PDBFile(str(cfg.path("prep", "complex_H.pdb")))
    ff = app.ForceField(*md["forcefield"])
    modeller = app.Modeller(pdb.topology, pdb.positions)
    n_protein = modeller.topology.getNumAtoms()
    log.info("Solvating (%s box, %.2f nm padding, %.2f M NaCl)",
             md["box_shape"], md["padding_nm"], md["ionic_strength_M"])
    modeller.addSolvent(ff, model=md["water_model"], padding=md["padding_nm"] * unit.nanometer,
                        boxShape=md["box_shape"],
                        ionicStrength=md["ionic_strength_M"] * unit.molar, neutralize=True)
    system = ff.createSystem(
        modeller.topology, nonbondedMethod=app.PME,
        nonbondedCutoff=md["nonbonded_cutoff_nm"] * unit.nanometer,
        constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4,
        hydrogenMass=md["hydrogen_mass_amu"] * unit.amu,
    )
    # Positional restraints (global k, switched off in production)
    restr = mm.CustomExternalForce("k_restr*periodicdistance(x, y, z, x0, y0, z0)^2")
    restr.addGlobalParameter("k_restr", 0.0)
    for p in ("x0", "y0", "z0"):
        restr.addPerParticleParameter(p)
    pos = modeller.getPositions().value_in_unit(unit.nanometer)
    for atom in modeller.topology.atoms():
        if atom.index < n_protein and atom.element is not None and atom.element.symbol != "H":
            restr.addParticle(atom.index, list(pos[atom.index]))
    restr.setName("PositionRestraint")
    system.addForce(restr)

    # Atomic, and the PDB last: _claim_build tests for both, so a reader that
    # sees the PDB is guaranteed a complete system.xml written by this same
    # process - never one process's XML beside another's co-ordinates.
    _write_atomic(sys_xml, lambda fh: fh.write(mm.XmlSerializer.serialize(system)))
    _write_atomic(start_pdb, lambda fh: app.PDBFile.writeFile(
        modeller.topology, modeller.positions, fh, keepIds=True))
    n_water = sum(1 for r in modeller.topology.residues() if r.name == "HOH")
    write_json({"n_atoms": modeller.topology.getNumAtoms(), "n_protein_atoms": n_protein,
                "n_waters": n_water,
                "box_nm": [list(map(float, v.value_in_unit(unit.nanometer)))
                           for v in modeller.topology.getPeriodicBoxVectors()]},
               cfg.path("md", "system_info.json"))
    log.info("System: %d atoms (%d protein, %d waters)",
             modeller.topology.getNumAtoms(), n_protein, n_water)


# ------------------------------------------------------------------------------
# one replica
# ------------------------------------------------------------------------------
def _load(cfg: Config):
    import openmm as mm
    from openmm import app

    with open(cfg.path("md", "system.xml")) as fh:
        system = mm.XmlSerializer.deserialize(fh.read())
    pdb = app.PDBFile(str(cfg.path("md", "solvated.pdb")))
    return system, pdb


def _integrator(cfg: Config, seed: int):
    import openmm as mm
    from openmm import unit

    md = cfg["md"]
    integ = mm.LangevinMiddleIntegrator(md["temperature_K"] * unit.kelvin,
                                        md["friction_per_ps"] / unit.picosecond,
                                        md["timestep_fs"] * unit.femtoseconds)
    integ.setRandomNumberSeed(seed)
    return integ


def _steps(cfg: Config, ps: float) -> int:
    return int(round(ps * 1000.0 / cfg["md"]["timestep_fs"]))


def _system_copy(cfg, system, barostat: bool):
    import copy

    import openmm as mm
    from openmm import unit

    md = cfg["md"]
    sysc = copy.deepcopy(system)
    if barostat:
        sysc.addForce(mm.MonteCarloBarostat(md["pressure_bar"] * unit.bar,
                                            md["temperature_K"] * unit.kelvin, 25))
    return sysc


def _context(cfg, system, seed, barostat: bool):
    import openmm as mm

    md = cfg["md"]
    sysc = _system_copy(cfg, system, barostat)
    platform = _platform(md["platform"])
    integ = _integrator(cfg, seed)
    ctx = mm.Context(sysc, integ, platform, _platform_props(platform, md["precision"]))
    return ctx, integ, sysc


def _device_tag(ctx) -> str:
    """Platform and, on CUDA, the device name - so a bad GPU names itself."""
    import socket

    host = socket.gethostname()
    plat = ctx.getPlatform()
    name = plat.getName()
    try:
        dev = plat.getPropertyValue(ctx, "DeviceName")
    except Exception:
        dev = ""
    return f"{host} {name}" + (f" ({dev})" if dev else "")


def _clash_note(ctx, topology) -> str:
    """Name the atoms carrying the largest force, so a clashing input structure
    identifies itself instead of hiding behind a single bad energy number.

    Call this BEFORE minimising - afterwards the clash is gone and the forces
    say nothing.
    """
    import numpy as np
    from openmm import unit

    try:
        f = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer)
        mag = np.linalg.norm(np.asarray(f), axis=1)
        # a non-finite force is the most interesting one, so rank it highest
        mag = np.where(np.isfinite(mag), mag, np.inf)
        atoms = list(topology.atoms())
        names = []
        for i in np.argsort(mag)[::-1][:3]:
            a = atoms[int(i)]
            ch = getattr(a.residue.chain, "id", a.residue.chain.index)
            names.append(f"{ch}:{a.residue.name}{a.residue.id}:{a.name}")
        return "worst-force atoms: " + ", ".join(names)
    except Exception:            # diagnostics must never mask the real error
        return "worst-force atoms: unavailable"


def _check_energy(ctx, replica: int, e0: float, e1: float) -> None:
    """Guard against a compute device returning corrupt arithmetic.

    The energy that has to be sane is the one AFTER minimisation: a solvated
    biomolecular system settles to a large negative potential energy. The
    pre-minimisation energy is not a device test at all - a freshly solvated
    structure can legitimately start non-finite or hugely positive when two
    atoms nearly superpose (an overlapping side chain, a hydroxyl hydrogen
    placed on a neighbour), and removing exactly that is what minimisation is
    for. Judging it as corruption rejects recoverable systems and, worse,
    blames the GPU for a defect in the input co-ordinates.

    So: fail when the minimised energy is non-finite or positive, or when
    minimisation moved uphill from a sane start. Those cannot happen on
    hardware that is adding up correctly, and on a faulty GPU they otherwise
    surface minutes later as an opaque "Particle coordinate is NaN" during
    heating, after the real cause has scrolled away.
    """
    import math

    bad = None
    if not math.isfinite(e1):
        bad = "minimised energy is not finite"
    elif e1 > 0:
        bad = "minimised potential energy is positive"
    elif math.isfinite(e0) and e0 <= 0 and e1 > e0:
        bad = "minimisation raised the energy"
    if bad is None:
        return
    start = f"{e0:,.0f}" if math.isfinite(e0) else "non-finite"
    raise RuntimeError(
        f"[rep{replica}] implausible energies on {_device_tag(ctx)}: {bad} "
        f"({start} -> {e1:,.0f} kJ/mol). Minimisation cannot end here on a "
        f"device that is adding up correctly, so this points at the compute "
        f"device rather than the structure. Re-run this replica elsewhere "
        f"(sbatch --exclude=<node>) and report the node to your cluster admins."
    )


def _save_state(ctx, path: Path):
    import openmm as mm

    state = ctx.getState(getPositions=True, getVelocities=True, getParameters=True,
                         enforcePeriodicBox=False)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        fh.write(mm.XmlSerializer.serialize(state))
    os.replace(tmp, path)


def _load_state(path: Path):
    import openmm as mm

    with open(path) as fh:
        return mm.XmlSerializer.deserialize(fh.read())


def equilibrate(cfg: Config, replica: int) -> Path:
    from openmm import unit

    md = cfg["md"]
    rdir = cfg.path("md", f"rep{replica}", "x").parent
    out_state = rdir / "equilibrated_state.xml"
    if out_state.exists():
        log.info("[rep%d] equilibration already done", replica)
        return out_state
    seed = int(md["seed"]) + 1000 * replica
    system, pdb = _load(cfg)
    T = md["temperature_K"]
    k0 = md["restraint_k_kj"]

    ctx, integ, _ = _context(cfg, system, seed, barostat=False)
    log.info("[rep%d] platform %s", replica, ctx.getPlatform().getName())
    ctx.setPositions(pdb.positions)
    ctx.setParameter("k_restr", k0)
    import openmm as mm
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy()
    kj0 = e0.value_in_unit(unit.kilojoule_per_mole)
    # A bad starting energy means clashing input co-ordinates, not a bad GPU.
    # Record which atoms before minimisation removes the evidence.
    clash = "" if (math.isfinite(kj0) and kj0 <= 0) else _clash_note(ctx, pdb.topology)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, int(md["minimize_max_iter"]))
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy()
    kj1 = e1.value_in_unit(unit.kilojoule_per_mole)
    log.info("[rep%d] minimised %.0f -> %.0f kJ/mol", replica, kj0, kj1)
    if clash:
        log.warning("[rep%d] pre-minimisation energy was %s: the input structure has "
                    "an atom clash, which minimisation is expected to resolve - %s",
                    replica, "non-finite" if not math.isfinite(kj0) else f"{kj0:,.0f} kJ/mol",
                    clash)
    _check_energy(ctx, replica, kj0, kj1)

    # heating
    n_heat = _steps(cfg, md["heat_ps"])
    ctx.setVelocitiesToTemperature(50 * unit.kelvin, seed)
    for i, temp in enumerate(np.linspace(50, T, 10)):
        integ.setTemperature(temp * unit.kelvin)
        integ.step(max(1, n_heat // 10))
    integ.setTemperature(T * unit.kelvin)
    integ.step(_steps(cfg, md["equil_nvt_ps"]))
    log.info("[rep%d] NVT done", replica)

    state = ctx.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
    del ctx, integ
    ctx, integ, _ = _context(cfg, system, seed + 1, barostat=True)
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions())
    ctx.setVelocities(state.getVelocities())
    n_npt = _steps(cfg, md["equil_npt_ps"])
    for frac in (1.0, 0.5, 0.25, 0.1, 0.0):
        ctx.setParameter("k_restr", k0 * frac)
        integ.step(max(1, n_npt // 5))
    ctx.setParameter("k_restr", 0.0)
    vol = ctx.getState().getPeriodicBoxVolume().value_in_unit(unit.nanometer ** 3)
    log.info("[rep%d] NPT done, box volume %.1f nm^3", replica, vol)
    ctx.setTime(0.0)
    ctx.setStepCount(0)
    _save_state(ctx, out_state)
    return out_state


def produce(cfg: Config, replica: int) -> list[Path]:
    from openmm import app, unit

    md = cfg["md"]
    rdir = cfg.path("md", f"rep{replica}", "x").parent
    info = read_json(cfg.path("md", "system_info.json"))
    prot_idx = np.arange(info["n_protein_atoms"])
    all_idx = np.arange(info["n_atoms"])
    n_chunks = max(1, math.ceil(md["production_ns"] / md["chunk_ns"]))
    chunk_steps = _steps(cfg, md["chunk_ns"] * 1000.0)
    interval = max(1, _steps(cfg, md["report_interval_ps"]))
    full_interval = _steps(cfg, md["full_system_interval_ps"]) if md["full_system_interval_ps"] else 0
    seed = int(md["seed"]) + 1000 * replica + 7
    system, pdb = _load(cfg)

    outputs = []
    prev_state = rdir / "equilibrated_state.xml"
    for c in range(n_chunks):
        tag = f"prod_{c:04d}"
        done = rdir / f"{tag}.done"
        xtc = rdir / f"{tag}.xtc"
        st = rdir / f"{tag}_state.xml"
        if done.exists():
            outputs.append(xtc)
            prev_state = st
            continue
        sysc = _system_copy(cfg, system, barostat=True)
        platform = _platform(md["platform"])
        sim = app.Simulation(pdb.topology, sysc, _integrator(cfg, seed + c), platform,
                             _platform_props(platform, md["precision"]))
        sim.context.setState(_load_state(prev_state))
        sim.context.setParameter("k_restr", 0.0)
        reps = [_make_reporter(xtc, interval, prot_idx)]
        if full_interval:
            reps.append(_make_reporter(rdir / f"{tag}_full.xtc", full_interval, all_idx))
        log_fh = open(rdir / f"{tag}.log", "w")
        sim.reporters.extend(reps)
        sim.reporters.append(app.StateDataReporter(
            log_fh, interval * 10, step=True, time=True, potentialEnergy=True,
            temperature=True, volume=True, density=True, speed=True))
        t0 = time.time()
        sim.step(chunk_steps)
        for r in reps:
            r.close()
        log_fh.close()
        _save_state(sim.context, st)
        done.touch()
        ns = md["chunk_ns"]
        log.info("[rep%d] chunk %d/%d done (%.2f ns/day)", replica, c + 1, n_chunks,
                 ns / ((time.time() - t0) / 86400.0))
        outputs.append(xtc)
        prev_state = st
        del sim
    return outputs


def run_simulation(cfg: Config, replicas: list[int] | None = None) -> None:
    build_system(cfg)
    reps = replicas if replicas is not None else list(range(int(cfg["md"]["replicas"])))
    for r in reps:
        equilibrate(cfg, r)
        produce(cfg, r)
