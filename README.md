# Percoll-induced interaction potential of red blood cells: analysis and figure code

Code and processed data for

> F. Maurer, K. Korneev, C. Haessig, L. Kaestner, C. Wagner, E. Koos, M. P. Lettinga, A. Darras,
> *Characterizing the Percoll-induced interaction potential of red blood cells from micro- to macro-scale*,
> submitted to Proceedings of the National Academy of Sciences (2026).

The repository reproduces every figure of the main text and the SI Appendix from the
processed measurements (optical-tweezer force curves, confocal pair distribution functions
g(r), photographs of the band patterns) and from the simulations of the band model.

## Contents

| Folder | Content |
|---|---|
| `analysis/` | Figure scripts (`fig*.py`), shared modules, the band-model solver and the simulation runs |
| `confocal/` | g(r) and coordination-number analysis of the confocal stacks (C. Haessig) |
| `data/` | Processed input data; `data/derived/` holds cached results of the simulations and analyses; `data/raw/` the one camera frame used for Fig. 5 |
| `figures/` | Output of the figure scripts (created on first run) |

### Figures

| Figure | Script | Output |
|---|---|---|
| Fig. 1 | `fig1_system.py` | `figure_1_intro.pdf` |
| Fig. 2 | `fig2_methods.py` | `figure_2_methods.pdf` |
| Fig. 3 | `fig3_micro.py` | `figure_3_micro.pdf` |
| Fig. 4 | `fig4_growth.py` | `figure_growth.pdf` |
| Fig. 5, SI Figs. S6, S8 | `fig5_bands.py` | `figure_5_bands.pdf`, `figureS_spacing.pdf`, `figureS_allconds.pdf` |
| Fig. 6 | `fig6_statemap.py` | `figure_6_map.pdf` |
| SI Fig. S1 | `figS1_boltzmann.py` | `figure_3_boltzmann.pdf` |
| SI Fig. S2 | `figS2_hnc.py` | `figureS1_hnc.pdf` |
| SI Fig. S3 | `figS3_axial.py` | `figureS3_axial.pdf` |
| SI Fig. S4 | `figS4_chainnet.py` | `figureS_chainnet.pdf` |
| SI Fig. S5 | `figS5_moment.py` | `figureS_moment.pdf` |
| SI Fig. S7 | `figS7_orientation.py` | `figureS_orientation.pdf` |
| SI Fig. S9 | `figS9_xiscan.py` | `figureS_xiscan.pdf` |
| SI Fig. S10 | `figS10_tweezer_setup.py` | `figureS_tweezer_setup.pdf` |
| SI Fig. S11 | `figS11_dilute.py` | `figureS_3pct.pdf` |
| SI Fig. S12 | `figS12_spectra.py` | `figureS_spectra.pdf` |
| SI Fig. S13 | `figS13_width.py` | `figureS_width.pdf` |

### Simulations

`solver_torch.py` is a PyTorch transcription of the CUDA solver of the band model
("Band pattern formation of erythrocytes in density gradients is due to competing aggregation and net buoyancy", Maurer et al., PNAS 2025, https://doi.org/10.1073/pnas.2515704122; code: https://github.com/FelixMaurer/RedPatterns). The runs whose results are cached in `data/derived/` are:

| Script | Result |
|---|---|
| `run_column_demo.py` | `fig1_demo.npz` (model demonstration, Fig. 2A-C) |
| `run_column.py` | `fig1_data.npz` |
| `run_bandtime.py` | `bandtime.npz`, `bandtime.csv` |
| `run_xiscan.py` | `xiscan_*.npz`, `xiscan_scores.json` (SI Fig. S9) |

`report_numbers.py` prints the numbers about the runs that the manuscript quotes.

## Usage

```bash
pip install -r requirements.txt
./make_figures.sh            # or: cd analysis && python3 fig3_micro.py
```

The figures use LaTeX for their text (matplotlib `usetex`), so a LaTeX installation with
`dvipng` and `cm-super` is needed. Tested with Python 3.11, numpy 2.5, scipy 1.18,
matplotlib 3.11, opencv 5.1, openpyxl 3.1 and torch 2.15.

## Data

| Data | Origin | Where |
|---|---|---|
| Optical-tweezer force curves | K. Korneev, Saarland University | processed: `data/tweezer_*`; as delivered: Zenodo, [doi:10.5281/zenodo.25008741](https://doi.org/10.5281/zenodo.25008741) |
| Confocal stacks, segmentation masks, g(r), coordination numbers | C. Haessig, KU Leuven | processed: `data/all_gr_curves*.csv`, `data/new_gr_20260623/`; raw stacks and masks: KU Leuven RDR, [doi:10.48804/VAPVWP](https://doi.org/10.48804/VAPVWP) |
| Segmentation (Omnipose model, training data, segmentation script) | C. Haessig, KU Leuven | KU Leuven RDR, [doi:10.48804/CNL04Y](https://doi.org/10.48804/CNL04Y) |
| Band patterns in the density gradient | Maurer et al., PNAS 2025, [doi:10.1073/pnas.2515704122](https://doi.org/10.1073/pnas.2515704122) | processed: `data/bandmap/`, `data/spectra/`; one camera frame: `data/raw/`; all camera frames of the IPS series and the frame of Fig. 1a: Zenodo, [doi:10.5281/zenodo.25008741](https://doi.org/10.5281/zenodo.25008741) |
| Simulation results | this work | `data/derived/` (regenerate with the `run_*.py` scripts) |

## License

MIT, see `LICENSE`. Copyright (c) 2026 Felix Maurer.

## Citation

If you use this code or data, please cite the paper (see also `CITATION.cff`):

```bibtex
@article{maurer2026percoll,
  author  = {Maurer, Felix and Korneev, Kirill and Haessig, Christoph and Kaestner, Lars and
             Wagner, Christian and Koos, Erin and Lettinga, Minne Paul and Darras, Alexis},
  title   = {Characterizing the Percoll-induced interaction potential of red blood cells
             from micro- to macro-scale},
  journal = {Proceedings of the National Academy of Sciences},
  year    = {2026},
  note    = {submitted}
}
```

The archived release of this repository: Zenodo, [doi:10.5281/zenodo.25008745](https://doi.org/10.5281/zenodo.25008745).

## Contact

Felix Maurer, Experimental Physics, Saarland University.
