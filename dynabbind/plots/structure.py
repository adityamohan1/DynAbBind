"""Structure figures entry point: PyMOL gallery (dynabbind.render) plus a ChimeraX
script (view.cxc) for anyone who prefers to refine the scene there."""
from __future__ import annotations

import logging
from pathlib import Path


log = logging.getLogger(__name__)


def _hex(c: str) -> str:
    return "0x" + c.lstrip("#")


def _sel(chain: str, resseq, icode: str = "") -> str:
    return f"(chain {chain} and resi {resseq}{icode or ''})"


def write_chimerax_script(R, pdb: Path) -> str:
    res = R.residues
    roles = res.drop_duplicates("chain_id").set_index("chain_id").role.to_dict()
    from ..render import pm      # same chain colours and hotspot ramp as the PyMOL renders

    ramp = list(pm.HOT_RAMP)
    stops = ":".join(f"{i / (len(ramp) - 1):g},{c}" for i, c in enumerate(ramp))
    L = [f"open {pdb}", "hide atoms", "cartoon", "set bgColor white", "graphics silhouettes true",
         "lighting soft"]
    for ch, role in roles.items():
        L.append(f"color /{ch} {pm.CHAIN_COLORS.get(role, '#cccccc')} target c")
    ag = [c for c, r in roles.items() if r == "antigen"]
    if ag:   # representative.pdb carries the hotspot score in the B-factor column
        L += [f"surface /{','.join(ag)}", f"color bfactor /{','.join(ag)} palette {stops} target s"]
    top = res[res.is_interface.astype(bool)].nlargest(24, "hotspot_score")
    for r in top.itertuples():
        L.append(f"show /{r.chain_id}:{r.resseq}{r.icode or ''} atoms")
    L += ["style stick", "hide H", "view"]
    return "\n".join(L) + "\n"


def render_structure(cfg, R) -> list[Path]:
    """PyMOL scene gallery (dynabbind.render) + a ChimeraX script for interactive work."""
    from ..render.gallery import make_structure_figures

    made = make_structure_figures(cfg, R)
    pdb = cfg.outdir / "analysis" / "representative.pdb"
    if pdb.exists():
        sdir = cfg.outdir / "figures" / "structure"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "view.cxc").write_text(write_chimerax_script(R, pdb))
    return made
