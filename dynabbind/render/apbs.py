"""Poisson–Boltzmann electrostatics with pdb2pqr (AMBER radii/charges, PROPKA
protonation at the config pH) and APBS (0.15 M NaCl, ε_protein 2, ε_water 78.54).
Each binding partner is solved on its own so the open-book faces show the
potential each side presents to the other."""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)


def _exe(name: str) -> str | None:
    cand = Path(sys.executable).parent / name
    return str(cand) if cand.exists() else shutil.which(name)


def available() -> bool:
    return bool(_exe("apbs") and _exe("pdb2pqr") or _exe("pdb2pqr30"))


def potential_map(pdb: Path, workdir: Path, ph: float = 7.4) -> Path | None:
    """Return the APBS .dx potential map for ``pdb`` (cached in ``workdir``)."""
    workdir.mkdir(parents=True, exist_ok=True)
    stem = pdb.stem
    dx = workdir / f"{stem}.dx"
    if dx.exists():
        return dx
    apbs = _exe("apbs")
    p2p = _exe("pdb2pqr") or _exe("pdb2pqr30")
    if not (apbs and p2p):
        log.warning("APBS/pdb2pqr not found: electrostatics skipped")
        return None
    pqr = workdir / f"{stem}.pqr"
    inp = workdir / f"{stem}.in"
    cmd = [p2p, "--ff=AMBER", "--keep-chain", "--titration-state-method=propka",
           f"--with-ph={ph}", f"--apbs-input={inp.name}", str(pdb.resolve()), pqr.name]
    r = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    if r.returncode != 0 or not inp.exists():
        log.warning("pdb2pqr failed: %s", r.stderr[-800:])
        return None
    text = inp.read_text()
    text = re.sub(r"write pot dx \S+", f"write pot dx {stem}", text)
    # 0.15 M NaCl, standard dielectrics
    text = re.sub(r"ion charge 1 conc [\d.]+ radius [\d.]+", "ion charge 1 conc 0.150 radius 2.0", text)
    text = re.sub(r"ion charge -1 conc [\d.]+ radius [\d.]+", "ion charge -1 conc 0.150 radius 1.8", text)
    inp.write_text(text)
    r = subprocess.run([apbs, inp.name], cwd=workdir, capture_output=True, text=True)
    if r.returncode != 0:
        log.warning("APBS failed: %s", (r.stdout + r.stderr)[-800:])
        return None
    out = sorted(workdir.glob(f"{stem}*.dx"))
    if not out:
        log.warning("APBS produced no map")
        return None
    if out[0] != dx:
        out[0].rename(dx)
    return dx
