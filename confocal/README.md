# Confocal analysis: pair distribution function g(r) and coordination numbers

Scripts by Christoph Haessig (KU Leuven) that compute g(r) and the coordination
numbers from the segmented confocal stacks. Their output is the input of the figure
scripts in `analysis/` (`data/all_gr_curves*.csv`, `data/new_gr_20260623/`,
`data/christoph_coordination_hist.csv`).

The segmentation (Omnipose model, training data and segmentation script), the raw
confocal stacks and the masks are archived in the KU Leuven research data repository
(RDR): [DOI to be added].

## Scripts

| Script | What it does |
|---|---|
| `pair_correlation.py` | g(r) of the cell centroids |
| `coordination_number.py` | Number of touching neighbours of every cell |

**Input:** the segmentation masks from the RDR, one 3D label image (`.tif`) per field of view
(0 = background, 1…N = cells). Both scripts remove cells touching the image boundary and keep cells
of 60–150 µm³.

```bash
python confocal/pair_correlation.py    path/to/masks
python confocal/coordination_number.py path/to/masks
```

Results are written to `confocal/output/` (one CSV per sample and a summary). The defaults are the
settings used in the paper; `--help` lists all parameters.
