# Acknowledgements and credits

DynAbBind stands on the work of others. This file says what came from where, so that
the original authors get credit and anyone reusing DynAbBind knows what to cite.

## Tools whose methods DynAbBind re-implements

DynAbBind **does not copy or bundle source code** from these projects. It
re-implements their published analysis ideas on top of MDTraj/NumPy, so that
all analyses run in one environment on the same set of frames. Their licences
therefore do not apply to DynAbBind's code. They do deserve the credit for the
methods, so **please cite them whenever you publish DynAbBind results.**

| Project | Authors | Licence | What DynAbBind takes from it | Where in DynAbBind |
|---|---|---|---|---|
| [DynaPIN](https://github.com/CSB-KaracaLab/DynaPIN) | CSB Karaca Lab (Barlas *et al.*) | Apache-2.0 | QC module: RMSD, Rg, RMSF and CAPRI iRMSD/LRMSD/Fnat/Fnonnat/DockQ relative to the starting complex. Residue-based module: Levy core/rim/support classes per frame, buried SASA, 50 % dynamic-interface threshold. Occupancy-over-time "barcode" plots. | `dynabbind/qc.py`, `dynabbind/sasa.py`, fig02, fig06, fig11 |
| [mdciao](https://github.com/gph82/mdciao) | Guillermo Pérez-Hernández, Peter W. Hildebrand | LGPL-3.0 | Residue–residue contact frequencies (closest heavy atom ≤ 4.5 Å by default), per-residue contact sums, flare (chord) plots, minimum-distance time traces | `dynabbind/contacts.py`, fig05, fig12 |
| [getcontacts](https://github.com/getcontacts/getcontacts) | getcontacts developers (Stanford, Dror lab and contributors) | Apache-2.0 | Interaction typing and geometric cut-offs: salt bridges, H-bonds (backbone/side chain), π-cation, π-stacking, T-stacking, hydrophobic, vdW, water bridges | `dynabbind/interactions.py`, `dynabbind/geometry.py` |
| [chimenodes](https://github.com/anirudhbhashyam/chimenodes) | Anirudh Bhashyam | MIT | The "glow" (bloom) look for structure renders. DynAbBind re-creates it as an image-space effect on PyMOL ray traces. | `dynabbind/render/post.py`, fig17 |
| [Molecular Nodes](https://github.com/BradyAJohnston/MolecularNodes) | Brady Johnston | GPL-3.0 | Inspiration for the emissive/bloom style that chimenodes builds on. No code used. | — |
| [ggsci](https://github.com/nanxstats/ggsci) | Nan Xiao | GPL-3.0 | The "NPG" hue set (after Nature Publishing Group figures). DynAbBind adjusts its colours in OKLCH to pass colour-blind checks; only the colour values are used, not code. | `dynabbind/plots/style.py`, `dynabbind/render/pm.py` |

## Software DynAbBind runs (runtime dependencies)

DynAbBind imports or calls these programs, unmodified, through their public APIs.
They are installed separately (see `envs/environment.yml`) and keep their own
licences.

* **OpenMM** and **PDBFixer**: Eastman *et al.*, *J. Phys. Chem. B* 128, 109–116 (2024) (OpenMM 8).
* **MDTraj**: McGibbon *et al.*, *Biophys. J.* 109, 1528–1532 (2015).
* **ANARCI** (+ HMMER): Dunbar & Deane, *Bioinformatics* 32, 298–300 (2016).
* **PyMOL** open-source: The PyMOL Molecular Graphics System, Schrödinger, LLC.
* **APBS**: Jurrus *et al.*, *Protein Sci.* 27, 112–128 (2018).
* **PDB2PQR / PROPKA**: Dolinsky *et al.*, *Nucleic Acids Res.* 32, W665–W667 (2004); Olsson *et al.*, *J. Chem. Theory Comput.* 7, 525–537 (2011).
* NumPy, SciPy, pandas, Matplotlib, PyYAML, Biopython.

## Methods and parameters to cite in a methods section

* Interface classes: Levy, *J. Mol. Biol.* 403, 660–670 (2010).
* DockQ: Basu & Wallner, *PLoS ONE* 11, e0161879 (2016).
* Force field: Amber ff14SB, Maier *et al.*, *J. Chem. Theory Comput.* 11, 3696–3713 (2015).
* Water model: TIP3P-FB, Wang, Martínez & Pande, *J. Phys. Chem. Lett.* 5, 1885–1891 (2014).
* Implicit solvent for MM/GBSA: GBn2, Nguyen, Roe & Simmerling, *J. Chem. Theory Comput.* 9, 2020–2034 (2013).
* Hydrogen-mass repartitioning: Hopkins *et al.*, *J. Chem. Theory Comput.* 11, 1864–1874 (2015).

## Example system

`examples/1VFB/1VFB.pdb` is the D1.3 Fv–hen egg-white lysozyme complex from
the RCSB Protein Data Bank (PDB entry 1VFB). PDB data are free of all copyright
restrictions (CC0). Please cite the original structure paper and the PDB
(Berman *et al.*, *Nucleic Acids Res.* 28, 235–242, 2000) if you use it.
