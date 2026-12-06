"""DynAbBind (Dynamics of Antibody Binding): antibody–antigen molecular dynamics
and interface analysis.

Stages
------
prep      PDBFixer clean-up, chain-role assignment, ANARCI/IMGT CDR annotation
simulate  OpenMM explicit-solvent MD (restartable, multi-replica)
analyze   QC (DynaPIN/CAPRI), contact frequencies (mdciao), typed interactions
          (getcontacts), Levy interface classes, interaction energies, hotspots
figures   Publication-grade vector figures + PyMOL structure renders

Methods are re-implemented (not imported) from:
  DynaPIN     https://github.com/CSB-KaracaLab/DynaPIN
  mdciao      https://github.com/gph82/mdciao
  getcontacts https://github.com/getcontacts/getcontacts
Please cite those tools alongside this pipeline.
"""

__version__ = "0.2.0"
