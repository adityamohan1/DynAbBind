# DynAbBind: antibody–antigen MD → interface hotspots → publication figures

[![tests](https://github.com/adityamohan1/DynAbBind/actions/workflows/tests.yml/badge.svg)](https://github.com/adityamohan1/DynAbBind/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

**DynAbBind** (*Dyn*amics of *Ab*-antigen *Bind*ing) is a molecular-dynamics
pipeline for antibody–antigen interfaces. It answers one question: **which
residues and interactions actually hold this complex together, and how stable
are they over time?**

## Introduction

A crystal structure or a docked or predicted model shows one snapshot of an
antibody bound to its antigen. Many contacts in that snapshot are transient.
Others, often a few CDR-H3 and CDR-L3 residues, carry most of the binding.
Molecular dynamics separates the two, but turning trajectories into a clear
answer usually means chaining several tools, each with its own conventions and
plots.

DynAbBind does the whole path from one YAML file:

1. **Simulate.** It prepares the complex (repair, protonation, ANARCI/IMGT CDR
   annotation, optional mutations) and runs independent explicit-solvent OpenMM
   replicas. Runs are chunked and restartable, ready for SLURM GPU clusters.
2. **Analyse the interface, frame by frame.** It computes:
   * CAPRI quality (iRMSD, Fnat, DockQ) against the starting complex;
   * contact frequencies;
   * typed interactions: salt bridges, H-bonds, π-cation and π-stacking,
     hydrophobic contacts and water bridges, each with its occupancy;
   * Levy core/rim/support burial classes;
   * per-residue interaction energies and MM/GBSA.

   These are combined into a **consensus hotspot score** for every paratope and
   epitope residue, with replica-to-replica error bars.
3. **Compare variants.** Point mutants are matched residue by residue to the
   wild type, giving Δ-energy, Δ-contact and Δ-hotspot maps and an
   interaction-fingerprint comparison.
4. **Report.** It draws 13 data figures and ray-traced PyMOL structure figures:
   * hotspot surfaces;
   * open-book APBS electrostatics;
   * residue-level interaction close-ups with occupancies;
   * translucent and glow styles.

   All of them share one colour and type system, and the PDF/SVG output keeps
   text editable.

It also analyses trajectories from GROMACS, AMBER or Desmond (skip the MD
stages), so the interface analysis can be used on its own.

```mermaid
flowchart LR
    A[PDB complex] --> B[prep<br/>repair · protonate · CDRs · mutate]
    B --> C[simulate<br/>OpenMM replicas on GPU]
    X[external trajectories<br/>GROMACS / AMBER / Desmond] -.-> D
    C --> D[analyze<br/>QC · contacts · interactions ·<br/>burial · energies · hotspot score]
    D --> E[figures<br/>data plots + structure renders]
    D --> F[compare<br/>WT vs mutants]
```

![Structure gallery](docs/images/fig14_structure_gallery.png)
*Example output for the D1.3–lysozyme complex (PDB 1VFB):*

* ***a*** epitope surface coloured by hotspot score;
* ***b*** H-bond donor/acceptor map of the paratope, with the epitope residues
  that contact it;
* ***c*** open-book electrostatics;
* ***d*** open-book hotspot footprint.

> **Built on the ideas of [DynaPIN](https://github.com/CSB-KaracaLab/DynaPIN),
> [mdciao](https://github.com/gph82/mdciao) and
> [getcontacts](https://github.com/getcontacts/getcontacts).**
> DynAbBind re-implements their analysis methods (no code is copied) so that every
> analysis runs in one environment on the same frames. If you use DynAbBind, please
> cite those tools as well. [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) lists
> exactly what comes from where, with licences and references.

## What it does

| Stage | What it does | Runs on |
|---|---|---|
| `prep` | PDBFixer repair, protonation at pH 7.4, ANARCI/IMGT chain roles and CDRs, optional point mutations | CPU, < 1 min |
| `simulate` | OpenMM explicit-solvent MD, N independent replicas, restartable chunks | GPU |
| `analyze` | QC, contacts, typed interactions, burial classes, energies, consensus hotspot score | CPU |
| `figures` | 13 data figures + structure figures (PDF/SVG with editable text, PNG at 600 dpi) | CPU |
| `structures` | structure figures only (fast iteration on views) | CPU |
| `variants` / `compare` | set up mutants, then compare them with the wild type | CPU |

| Analysis | Method from | Module |
|---|---|---|
| QC: RMSD, Rg, RMSF, CAPRI iRMSD / LRMSD / Fnat / Fnonnat / DockQ vs the starting complex | DynaPIN | `dynabbind/qc.py` |
| Levy core / rim / support classes per frame, buried SASA, 50 % "dynamic interface" threshold | DynaPIN | `dynabbind/sasa.py` |
| Residue contact frequency (closest heavy atom ≤ 4.5 Å), contact sums, flare plots, distance traces | mdciao | `dynabbind/contacts.py` |
| Typed interactions: salt bridge, H-bond (bb/sc), π-cation, π-stack, T-stack, hydrophobic, vdW, water bridges, with getcontacts' geometric cut-offs | getcontacts | `dynabbind/interactions.py` |
| Residue-pair interaction energy (LJ + Coulomb, ε = 4r) and single-trajectory MM/GBSA (GBn2) | new in DynAbBind | `dynabbind/energy.py` |
| Consensus hotspot score (contacts + specific interactions + burial + energy, percentile-ranked) | new in DynAbBind | `dynabbind/hotspots.py` |
| Ray-traced structure scenes, open-book APBS electrostatics, silhouettes, glow | new in DynAbBind (glow after chimenodes) | `dynabbind/render/` |

## Install

DynAbBind needs OpenMM, PDBFixer, ANARCI, PyMOL (open-source) and APBS. These come
from conda, so install with the provided environment:

```bash
git clone https://github.com/adityamohan1/DynAbBind.git
cd DynAbBind
mamba env create -p envs/dynabbind -f envs/environment.yml   # or: conda env create ...
envs/dynabbind/bin/pip install --no-deps -e .
envs/dynabbind/bin/python -m openmm.testInstallation         # check that the GPU is visible
```

On a login node without a GPU, set `CONDA_OVERRIDE_CUDA=12.4` before
`env create` so that the CUDA build of OpenMM is selected. If you only want the
analysis and data figures for existing trajectories (`analysis.external`),
`pip install -e .` covers that part. `prep`, `simulate` and the structure
renders still need the conda packages.

## Quick start (minutes, CPU or GPU)

```bash
cd examples/1VFB
../../envs/dynabbind/bin/dynabbind prep     -c config_smoke.yaml
../../envs/dynabbind/bin/dynabbind simulate -c config_smoke.yaml
../../envs/dynabbind/bin/dynabbind analyze  -c config_smoke.yaml
../../envs/dynabbind/bin/dynabbind figures  -c config_smoke.yaml   # -> results_smoke/figures/
```

The smoke test is D1.3 Fv with hen egg-white lysozyme (PDB 1VFB, 61k atoms,
80 ps). It is **not science**, only a check that every stage runs. Even so, its
top residues (VH Y101/D100, VL Y50/W92, HEL Q121) match published
alanine-scanning hotspots for this complex. A production run (3 × 100 ns) takes
about 7 h per replica on one A5000-class GPU (~350 ns/day).

## Your own complex

1. Copy `examples/1VFB/config.yaml` next to your PDB. Edit `system.input_pdb`
   and the chain IDs, or set all three chain lists to `null` to let ANARCI
   decide (scFvs and nanobodies are recognised).
2. On a SLURM cluster, submit the whole pipeline with dependencies. Edit the
   partition names at the top of the `slurm/*.sbatch` files first.

```bash
slurm/submit_pipeline.sh path/to/config.yaml 3 gpu-partition-name
```

   Or run the stages by hand:

```bash
dynabbind prep -c config.yaml
dynabbind simulate -c config.yaml -r 0      # one call per replica (e.g. a SLURM array)
dynabbind analyze -c config.yaml
dynabbind figures -c config.yaml
```

A replica that hits the wall time resumes from its last completed chunk when
resubmitted. The state is saved as portable XML, so a replica can move between
GPU types.

### Trajectories from GROMACS / AMBER / Desmond

Skip `prep`/`simulate` and point `analysis.external` at protein-only
trajectories with molecules made whole (`gmx trjconv -pbc mol`):

```yaml
analysis:
  external:
    topology: protein.pdb
    replicas: {rep0: [run1.xtc], rep1: [run2.xtc]}
```

### Mutants and variant comparison

```bash
dynabbind variants -c config.yaml -m B:Y101A -m "A:W92A,B:D100A"   # one mutation set per -m
# -> variants/<name>/config.yaml (PDBFixer applies the mutations in prep) + variants/compare.yaml
# run prep / simulate / analyze for each variant config exactly as for the WT, then
dynabbind compare -c variants/compare.yaml
```

Residues are matched by chain and PDB number, so mutants line up with the WT.
`comparison/` holds tables and figV1–V6:

* Δ interaction-energy, Δ contact and Δ hotspot heatmaps (mutated sites boxed);
* global metrics (MM/GBSA, buried SASA, DockQ, iRMSD);
* an interaction-fingerprint dot matrix;
* an alignment of each variant's MD structure.

## Figures

| | |
|---|---|
| ![](docs/images/fig01_summary.png) | ![](docs/images/fig15_interaction_closeups.png) |
| **fig01** summary: DockQ, iRMSD, contact map, flare plot, paratope/epitope hotspots | **fig15** residue-level close-ups, dashes coloured by interaction family with occupancy |
| ![](docs/images/fig09_interaction_network.png) | ![](docs/images/fig17_structure_styles.png) |
| **fig09** paratope–epitope network, edge width = occupancy | **fig17** overview styles: classic · translucent + silhouettes · glow |

```
figures/
  fig01_summary               composite: DockQ, iRMSD, contact map, flare plot, hotspots
  fig02_qc_timeseries         RMSD, iRMSD, LRMSD, Fnat, DockQ (CAPRI bands), buried SASA
  fig03_rmsf_cdr              Cα RMSF per chain, CDRs shaded, interface residues ticked
  fig04_contact_map           paratope × epitope contact frequency, dominant specific interaction marked
  fig05_flareplot             chord diagram of contacts, coloured by interaction family
  fig06_interaction_fingerprint  occupancy barcode over time for the top specific interactions
  fig07_hotspots              consensus score + per-family occupancy dot matrix
  fig08_energy_decomposition  vdW / electrostatic per residue
  fig09_interaction_network   bipartite paratope–epitope network
  fig10_cdr_contributions     share of contacts, burial and energy per CDR / framework region
  fig11_levy_classes          core / support / rim occupancy per residue
  fig12_contact_timetraces    minimum-distance traces of the most frequent contacts
  fig13_mmgbsa                ΔG(MM/GBSA) over time and per replica
  fig14_structure_gallery     complex + hotspot surface · paratope H-bond donor/acceptor surface ·
                              open-book APBS electrostatics · open-book hotspot footprint
  fig15_interaction_closeups  most persistent H-bonds / salt bridges / π contacts, occupancy on each dash
  fig16_alignment             start vs MD representative per replica, CDR-H3 sequence + RMSD
  fig17_structure_styles      overview in three styles (choose with figures.overview_style)
  structure/                  every scene as PNG + PyMOL session (.pse), each also as a stand-alone
                              labelled figure, APBS maps, and a ChimeraX script (view.cxc)
```

### One visual language

All figures share one style module (`dynabbind/plots/style.py`, with the structure
counterpart in `dynabbind/render/pm.py`), and `tests/test_style.py` enforces it.

* **Type.** Arial throughout, as editable text (PDF Type 42, SVG `<text>`), on a
  fixed scale derived from `figures.font_size` (7 pt default):
  5.5 / 6 / 7 / 8 pt, with 9 pt bold panel letters. Structure labels are not
  drawn by PyMOL. Their 3-D anchors are projected to the image and set by
  Matplotlib in the same font, laid out so that they never overlap. Figure
  widths follow journal columns (89 / 120 / 183 mm).
* **Hue means something.** Colour is reserved for:
  * interaction families (identical in plots, structure dashes and legends):
    salt bridge navy, H-bond red, π teal, hydrophobic ochre, water bridge cyan;
  * the hotspot ramp (white → red);
  * chain identity in structures: VH navy, VL teal, antigen warm grey/red.

  Replicas, energy terms, Levy classes, CDR vs framework and WT vs variant are
  drawn in neutral inks. So a coloured mark in a data plot always means an
  interaction family.
* **Palette.** `figures.palette: npg` (default) uses the Nature Publishing
  Group hues. They are adjusted in OKLCH so that adjacent slots stay apart under
  colour-vision deficiency (worst adjacent protan ΔE 10.4). `classic` keeps the
  earlier gold/violet scheme.

### Structure rendering

Scenes are rendered headless with open-source PyMOL (`pymol2`), ray-traced at
600 dpi. Views are computed from the interface geometry, so no manual camera
work is needed:

* **Open book.** Each binding face is rotated 90° toward the viewer about a
  shared hinge.
* **Electrostatics.** APBS is run on the opened coordinates (AMBER
  radii/charges from pdb2pqr, PROPKA protonation at `system.ph`, 0.15 M) and
  shown at ±5 kT/e.

Two image-space effects are composited onto the ray traces
(`dynabbind/render/post.py`), so neither OpenGL nor ChimeraX is needed on a cluster:

* **Silhouettes** (`figures.silhouettes`, 0 = off). PyMOL's `ray_trace_mode 2`
  outline passes are thickened and multiplied in, which gives the ChimeraX
  `graphics silhouettes` look. Cartoon outlines show through translucent
  surfaces.
* **Glow** (`figures.glow`), after the bloom look of
  [chimenodes](https://github.com/anirudhbhashyam/chimenodes) / Molecular
  Nodes. An emission pass lights only the top paratope and epitope hotspot
  residues, with brightness proportional to their hotspot score. The glow is
  therefore data, not decoration.

## Defaults worth knowing

* Amber ff14SB + TIP3P-FB, 0.15 M NaCl, rhombic dodecahedron with 1.0 nm
  padding, 300 K / 1 bar, 4 fs time step with hydrogen-mass repartitioning.
* Equilibration runs in this order: restrained minimisation, heating from 50 to
  300 K, NVT, then NPT with the restraints released in five steps.
* Production defaults to 3 × 100 ns with frames every 100 ps. The first 10 ns
  are dropped from all statistics (`analysis.skip_ns`).
* Error bars are the SD across replicas. Use ≥ 3 replicas for anything you
  publish.

## Outputs

```
prep/        complex_H.pdb, residues.csv (role, IMGT number, CDR per residue)
md/          system.xml, solvated.pdb, rep*/prod_*.xtc (+ *_full.xtc with water)
analysis/
  summary.json                       headline numbers and top residues
  representative.pdb                 MD frame nearest the mean interface; B-factor = hotspot score
  tables/residues_hotspots.csv       main table: every residue, every metric, score and rank
  tables/contacts_summary.csv        residue-pair contact frequencies (mean ± SD over replicas)
  tables/interactions_atoms_summary.csv   atom-level H-bonds / salt bridges / π with occupancies
  tables/interactions_pairs_summary.csv   residue-pair occupancies per interaction type
  tables/antibody_region_contributions.csv  % of contacts / burial / energy per CDR and framework
  tables/qc_timeseries.csv, rmsf.csv, sasa_levy_residues.csv, energy_*.csv, mmgbsa_timeseries.csv
figures/     see above
```

## Caveats for a methods section

* Interaction energies use ε = 4r and no desolvation term. They rank residues;
  they are not ΔG. MM/GBSA omits entropy, so compare it only between closely
  related complexes (for example, mutants of one antibody).
* The hotspot score is a rank aggregate. Validate the top residues with alanine
  scanning (experimental or computational) before calling them hotspots.
* CAPRI metrics are relative to the *starting* structure. For a docked or
  predicted model they measure drift from that model, not accuracy.

## Citing

Please cite DynAbBind ([CITATION.cff](CITATION.cff)) **and** the work it builds on:

* **DynaPIN**: Barlas *et al.*, *J. Mol. Biol.* 438, 169942 (2026). https://github.com/CSB-KaracaLab/DynaPIN
* **mdciao**: Pérez-Hernández & Hildebrand, *PLoS Comput. Biol.* (2025). https://github.com/gph82/mdciao
* **getcontacts**: https://getcontacts.github.io
* **OpenMM 8**: Eastman *et al.*, *J. Phys. Chem. B* (2024).
* **MDTraj**: McGibbon *et al.*, *Biophys. J.* (2015).
* **ANARCI**: Dunbar & Deane, *Bioinformatics* (2016).
* **APBS**: Jurrus *et al.*, *Protein Sci.* (2018).
* **PyMOL**: Schrödinger, LLC.
* **Levy interface classes**: *J. Mol. Biol.* 403, 660 (2010).

[ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) has the full list, including the
force field, water model and implicit-solvent references.

## License

DynAbBind is released under the [MIT License](LICENSE). The tools it re-implements
or calls keep their own licences: DynaPIN Apache-2.0, mdciao LGPL-3.0,
getcontacts Apache-2.0, chimenodes MIT, plus OpenMM, PyMOL and APBS under their
own terms. No third-party source code is included in this repository.
