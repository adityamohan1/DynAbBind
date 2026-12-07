"""Antibody chain detection and CDR annotation with ANARCI.

ANARCI is optional: without it, chain roles must be supplied in the config and
residues are labelled only by chain (no CDR regions).
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "CYX": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "HID": "H", "HIE": "H", "HIP": "H", "HSD": "H",
    "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L", "LYS": "K", "LYN": "K", "MET": "M",
    "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "ASH": "D", "GLH": "E", "SEC": "U", "MSE": "M",
}

# CDR boundaries per numbering scheme (inclusive, by integer position; insertion
# codes inherit the integer position's region).
CDR_DEFS = {
    "imgt": {
        "H": {"CDR1": (27, 38), "CDR2": (56, 65), "CDR3": (105, 117)},
        "L": {"CDR1": (27, 38), "CDR2": (56, 65), "CDR3": (105, 117)},
    },
    "kabat": {
        "H": {"CDR1": (31, 35), "CDR2": (50, 65), "CDR3": (95, 102)},
        "L": {"CDR1": (24, 34), "CDR2": (50, 56), "CDR3": (89, 97)},
    },
    "chothia": {
        "H": {"CDR1": (26, 32), "CDR2": (52, 56), "CDR3": (95, 102)},
        "L": {"CDR1": (24, 34), "CDR2": (50, 56), "CDR3": (89, 97)},
    },
}
FR_ORDER = ["FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4"]


def region_for(position: int, chain_class: str, scheme: str) -> str:
    """Return 'CDR1'..'CDR3' or 'FR1'..'FR4' for a numbered position."""
    defs = CDR_DEFS[scheme]["H" if chain_class == "H" else "L"]
    c1, c2, c3 = defs["CDR1"], defs["CDR2"], defs["CDR3"]
    if position < c1[0]:
        return "FR1"
    if position <= c1[1]:
        return "CDR1"
    if position < c2[0]:
        return "FR2"
    if position <= c2[1]:
        return "CDR2"
    if position < c3[0]:
        return "FR3"
    if position <= c3[1]:
        return "CDR3"
    return "FR4"


def have_anarci() -> bool:
    # hmmscan lives next to the interpreter when the env is not activated
    import os
    import sys

    bindir = os.path.dirname(sys.executable)
    if bindir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
    try:
        import anarci  # noqa: F401
        return True
    except Exception:
        return False


def number_chain(seq: str, scheme: str = "imgt"):
    """Number one chain sequence.

    Returns a list of domains, each a dict with keys
    ``chain_class`` ('H' or 'L'), ``chain_type`` (H/K/L) and
    ``positions``: {seq_index: (int_position, icode)}.
    Empty list if the chain is not an antibody variable domain.
    """
    from anarci import anarci

    numbering, details, _ = anarci([("q", seq)], scheme=scheme, output=False)
    domains = []
    if numbering[0] is None:
        return domains
    for (num_list, start, end), det in zip(numbering[0], details[0]):
        ctype = det["chain_type"]
        if ctype not in ("H", "K", "L"):
            continue  # TCR domains etc.
        positions = {}
        i = start
        for (pos, icode), aa in num_list:
            if aa == "-":
                continue
            positions[i] = (int(pos), icode.strip())
            i += 1
        domains.append({"chain_type": ctype, "chain_class": "H" if ctype == "H" else "L",
                        "positions": positions})
    return domains


def annotate_chains(chains: list[dict], cfg_system: dict) -> dict:
    """Assign roles and per-residue regions.

    Parameters
    ----------
    chains : list of {"id": str, "seq": str}
    cfg_system : the ``system`` config section

    Returns
    -------
    dict chain_id -> {"role": heavy|light|scfv|antigen,
                       "regions": [region per residue],
                       "numbers": [scheme number string per residue or ""]}
    """
    scheme = cfg_system.get("numbering_scheme", "imgt")
    heavy = set(cfg_system.get("heavy_chains") or [])
    light = set(cfg_system.get("light_chains") or [])
    scfv = set(cfg_system.get("scfv_chains") or [])
    antigen = set(cfg_system.get("antigen_chains") or [])
    use_anarci = have_anarci()
    if not use_anarci:
        log.warning("ANARCI not importable: CDRs will not be annotated.")
        if not (heavy or light or scfv):
            raise RuntimeError("ANARCI unavailable: set system.heavy_chains / "
                               "light_chains / scfv_chains in the config.")

    out = {}
    for ch in chains:
        cid, seq = ch["id"], ch["seq"]
        regions = ["" for _ in seq]
        numbers = ["" for _ in seq]
        domains = number_chain(seq, scheme) if use_anarci else []
        classes = {d["chain_class"] for d in domains}

        if cid in antigen:
            role = "antigen"
            domains = []
        elif cid in heavy:
            role = "heavy"
        elif cid in light:
            role = "light"
        elif cid in scfv:
            role = "scfv"
        elif classes == {"H", "L"}:
            role = "scfv"
        elif classes == {"H"}:
            role = "heavy"
        elif classes == {"L"}:
            role = "light"
        else:
            role = "antigen"

        if role != "antigen":
            for d in domains:
                tag = "H" if d["chain_class"] == "H" else "L"
                for i, (pos, ic) in d["positions"].items():
                    regions[i] = f"{region_for(pos, d['chain_class'], scheme)}-{tag}"
                    numbers[i] = f"{pos}{ic}"
            # residues outside variable domains (constant domains, linkers)
            for i in range(len(seq)):
                if not regions[i]:
                    regions[i] = "Const" if domains else (f"{role[0].upper()}")
        else:
            regions = ["Ag"] * len(seq)
        out[cid] = {"role": role, "regions": regions, "numbers": numbers,
                    "domains": [d["chain_type"] for d in domains]}
        log.info("chain %s: role=%s domains=%s len=%d", cid, role,
                 out[cid]["domains"], len(seq))
    return out


def pretty_region(region: str) -> str:
    """'CDR3-H' -> 'CDR-H3', 'FR2-L' -> 'FR-L2', other strings unchanged."""
    if region.startswith(("CDR", "FR")) and "-" in region:
        base, tag = region.split("-")
        kind = "CDR" if base.startswith("CDR") else "FR"
        return f"{kind}-{tag}{base[len(kind):]}"
    return region
