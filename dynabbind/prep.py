"""Structure preparation (stage 1).

PDBFixer repairs the input (missing atoms, internal gaps, non-standard
residues), OpenMM adds hydrogens at the requested pH using the force field's
protonation templates, and ANARCI assigns antibody chain roles and CDRs.

Outputs (in <outdir>/prep/):
  complex_H.pdb     protonated protein, original chain IDs/numbering kept
  residues.csv      one row per residue: role, region, labels  (used everywhere downstream)
  chains.json       chain -> role
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from .config import Config, write_json
from .numbering import THREE_TO_ONE, annotate_chains, pretty_region

log = logging.getLogger(__name__)

ANTIBODY_ROLES = ("heavy", "light", "scfv")


def residue_label(chain_id: str, resname: str, resseq, icode: str = "") -> str:
    return f"{chain_id}:{THREE_TO_ONE.get(resname, 'X')}{resseq}{icode or ''}"


def build_residue_table(chains: list[dict], annotation: dict) -> pd.DataFrame:
    """chains: [{"id", "residues": [(resname, resseq, icode)]}]"""
    rows = []
    idx = 0
    for ci, ch in enumerate(chains):
        ann = annotation[ch["id"]]
        for k, (resname, resseq, icode) in enumerate(ch["residues"]):
            region = ann["regions"][k]
            role = ann["role"]
            rows.append({
                "res_index": idx,
                "chain_index": ci,
                "chain_id": ch["id"],
                "resname": resname,
                "aa": THREE_TO_ONE.get(resname, "X"),
                "resseq": int(resseq),
                "icode": (icode or "").strip(),
                "role": role,
                "group": "antibody" if role in ANTIBODY_ROLES else "antigen",
                "region": pretty_region(region),
                "scheme_number": ann["numbers"][k],
                "label": residue_label(ch["id"], resname, resseq, (icode or "").strip()),
            })
            idx += 1
    df = pd.DataFrame(rows)
    df["is_cdr"] = df["region"].str.startswith("CDR")
    return df


ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items()
                if k in ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                         "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL")}
MUT_RE = re.compile(r"^(?P<chain>[^:]+):(?P<wt>[A-Z])(?P<num>-?\d+)(?P<icode>[a-z]?)(?P<mut>[A-Z])$")


def parse_mutation(m: str) -> dict:
    """'B:Y101A' -> chain B, Tyr101 -> Ala. Insertion codes are lower case: 'H:G100aA'."""
    hit = MUT_RE.match(m.strip())
    if not hit:
        raise ValueError(f"Bad mutation '{m}': use CHAIN:WTnumMUT, e.g. B:Y101A (icode lower case: H:G100aA)")
    d = hit.groupdict()
    d["icode"] = d["icode"].upper()
    return d


def apply_mutations(fixer, mutations: list[str]) -> None:
    by_chain: dict[str, list[str]] = {}
    for m in mutations:
        d = parse_mutation(m)
        res = next((r for c in fixer.topology.chains() if c.id == d["chain"] for r in c.residues()
                    if r.id == d["num"] and (r.insertionCode or "").strip() == d["icode"]), None)
        if res is None:
            raise ValueError(f"Mutation {m}: residue not found in chain {d['chain']}")
        if THREE_TO_ONE.get(res.name) != d["wt"]:
            raise ValueError(f"Mutation {m}: residue is {res.name}, not {d['wt']}")
        if d["icode"]:
            raise ValueError(f"Mutation {m}: PDBFixer cannot mutate insertion-code residues")
        by_chain.setdefault(d["chain"], []).append(f"{res.name}-{d['num']}-{ONE_TO_THREE[d['mut']]}")
    for chain, muts in by_chain.items():
        log.info("Mutating chain %s: %s", chain, ", ".join(muts))
        fixer.applyMutations(muts, chain)


def run_prep(cfg: Config) -> pd.DataFrame:
    from openmm.app import ForceField, Modeller, PDBFile
    from pdbfixer import PDBFixer

    sysc = cfg["system"]
    src = sysc["input_pdb"]
    if not src or not Path(src).exists():
        raise FileNotFoundError(f"system.input_pdb not found: {src}")
    log.info("Preparing %s", src)

    fixer = PDBFixer(filename=src)
    wanted = set((sysc.get("heavy_chains") or []) + (sysc.get("light_chains") or [])
                 + (sysc.get("scfv_chains") or []) + (sysc.get("antigen_chains") or []))
    if wanted:
        drop = [c.id for c in fixer.topology.chains() if c.id not in wanted]
        if drop:
            log.info("Removing chains not listed in config: %s", drop)
            fixer.removeChains(chainIds=drop)

    apply_mutations(fixer, sysc.get("mutations") or [])
    fixer.findMissingResidues()
    mode = sysc.get("add_missing_residues", "internal")
    chains = list(fixer.topology.chains())
    if mode == "none":
        fixer.missingResidues = {}
    elif mode == "internal":
        fixer.missingResidues = {
            key: val for key, val in fixer.missingResidues.items()
            if 0 < key[1] < len(list(chains[key[0]].residues()))
        }
    if fixer.missingResidues:
        log.info("Modelling %d missing segment(s)", len(fixer.missingResidues))
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=bool(sysc.get("keep_waters", False)))
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()

    ff = ForceField(*cfg["md"]["forcefield"])
    modeller = Modeller(fixer.topology, fixer.positions)
    if not sysc.get("keep_waters", False):
        modeller.delete([r for r in modeller.topology.residues() if r.name == "HOH"])
    modeller.addHydrogens(ff, pH=float(sysc.get("ph", 7.4)))

    out_pdb = cfg.path("prep", "complex_H.pdb")
    with open(out_pdb, "w") as fh:
        PDBFile.writeFile(modeller.topology, modeller.positions, fh, keepIds=True)
    log.info("Wrote %s (%d atoms)", out_pdb, modeller.topology.getNumAtoms())

    chain_info = []
    for ch in modeller.topology.chains():
        res = [r for r in ch.residues() if r.name != "HOH"]
        if not res:
            continue
        chain_info.append({
            "id": ch.id,
            "seq": "".join(THREE_TO_ONE.get(r.name, "X") for r in res),
            "residues": [(r.name, r.id, r.insertionCode) for r in res],
        })
    annotation = annotate_chains(chain_info, sysc)
    table = build_residue_table(chain_info, annotation)
    table.to_csv(cfg.path("prep", "residues.csv"), index=False)
    write_json({c: a["role"] for c, a in annotation.items()}, cfg.path("prep", "chains.json"))

    n_ab = (table.group == "antibody").sum()
    n_ag = (table.group == "antigen").sum()
    if n_ab == 0 or n_ag == 0:
        raise RuntimeError(f"Need antibody and antigen residues; got {n_ab} / {n_ag}. "
                           "Set system.heavy_chains / light_chains / scfv_chains / "
                           "antigen_chains.")
    log.info("Residues: antibody=%d antigen=%d, CDR residues=%d", n_ab, n_ag, table.is_cdr.sum())
    return table


def annotate_external_topology(cfg: Config, top) -> pd.DataFrame:
    """Residue table for a trajectory produced outside this pipeline (mdtraj Topology)."""
    chain_info = []
    used = set()
    for ch in top.chains:
        res = [r for r in ch.residues if r.is_protein]
        if not res:
            continue
        cid = getattr(ch, "chain_id", None) or chr(ord("A") + ch.index)
        while cid in used:  # duplicated chain IDs (e.g. GROMACS) -> make unique
            cid = cid + "'"
        used.add(cid)
        chain_info.append({
            "id": cid,
            "seq": "".join(THREE_TO_ONE.get(r.name, "X") for r in res),
            "residues": [(r.name, r.resSeq, "") for r in res],
        })
    annotation = annotate_chains(chain_info, cfg["system"])
    return build_residue_table(chain_info, annotation)
