"""Publication structure renders driven by the MD analysis (PyMOL Python API).

Scenes (each writes <name>.png at 600 dpi plus <name>.pse for hand-tuning):
  overview          VH/VL cartoon + antigen surface coloured by hotspot score
  interface_hbond   paratope surface coloured by H-bond donor/acceptor, epitope ball-and-stick
  electrostatics    open-book APBS potential of paratope and epitope faces (+ footprints, 1 nm bar)
  footprint         open-book coloured by consensus hotspot score
  closeup_*         residue-level views of the most persistent interactions with occupancy labels
  alignment         start structure vs MD representatives (or variants), CDR-H3 RMSD in each panel
"""
