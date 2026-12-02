#!/usr/bin/env python3
# Code for the paper
#   "Characterizing the Percoll-induced interaction potential of red blood cells
#    from micro- to macro-scale"
#   F. Maurer, K. Korneev, C. Haessig, L. Kaestner, C. Wagner, E. Koos,
#   M. P. Lettinga, A. Darras (submitted to PNAS)
#
# Copyright (c) 2026 Felix Maurer
# Licensed under the MIT License, see LICENSE.
# SPDX-License-Identifier: MIT
"""SI Figure S12: spectral comparison of measurement and models.

(a) centroids of the five banded samples: measured, model at ell = 270 um, Ref. maurer2025band;
(b) centroid against ell, (c) W1 against ell, for IPS 90 % and <psi> = 4 %.
Writes figures/figureS_spectra.pdf.
"""
import os, sys
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
import figstyle as fs
import spectra_compare as SC
from matplotlib.lines import Line2D

D = SC.load()
S90 = SC.ell_scan("ips90", ["n1024_ips90.npz"]); S4 = SC.ell_scan("hct4", ["n1024_hct4.npz", "n1024_hct4_bracket.npz"])
C90, C76 = SC.cmap(SC.norm(90)), SC.cmap(SC.norm(76))


def err(ax, S, i, col, dx, hair):
    ls = sorted(S); v = [S[l][i] for l in ls]; m = np.array([x.mean() for x in v])
    e = ax.errorbar(np.array(ls) + dx, m, yerr=[m - [x.min() for x in v], [x.max() for x in v] - m], fmt="o", ms=4, mfc="white", mec=col, mew=1.0,
                    ecolor=col, capsize=1.2, elinewidth=0.6, zorder=3)
    if hair:
        SC.outline(e)


def draw(fig):
    c = fig.add_axes([0.13, 0.66, 0.855, 0.31])
    SC.draw_centroids(c, D, fs.PT)
    a = fig.add_axes([0.075, 0.09, 0.40, 0.38]); b = fig.add_axes([0.585, 0.09, 0.40, 0.38])
    panels = {"a": [c], "b": [a], "c": [b]}
    l = np.array([222, 338.0])
    a.plot(l, 2 * np.pi * np.sqrt(2) * l / 1000, "k--", lw=0.8, zorder=1)
    a.axhline(SC.cen(SC.A["ips90"]), color=C90, lw=1.1, path_effects=SC.HAIR, zorder=2)
    a.axhline(SC.cen(SC.A["hct4"]), color=C76, lw=1.1, zorder=2)
    err(a, S90, 0, C90, -1.5, True); err(a, S4, 0, C76, 1.5, False)
    a.set_xlim(222, 338); a.set_ylim(1.9, 3.1)
    a.set_xlabel(r"$\ell$ ($\upmu$m)"); a.set_ylabel("centroid (mm)")
    err(b, S90, 1, C90, -1.5, True); err(b, S4, 1, C76, 1.5, False)
    b.axhline(SC.W1(SC.A["pub4"], SC.A["hct4"]), color=SC.CPUB, lw=0.9, ls=":")
    b.set_xlim(222, 338); b.set_ylim(0, 0.45)
    b.set_xlabel(r"$\ell$ ($\upmu$m)"); b.set_ylabel(r"$W_1$")
    hh = [Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=C90, mew=1.0, label="90/3"),
          Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=C76, mew=1.0, label="76/4")]
    b.legend(handles=hh, loc="upper right", ncol=2, columnspacing=0.9, handletextpad=0.2)
    return panels, dict(rows=[["a"], ["b", "c"]], cols=[["a", "b"]])


if __name__ == "__main__":
    fs.set_style()
    r = fs.build(draw, os.path.join(OUT, "figureS_spectra.pdf"), print_width_in=fs.TEXTWIDTH, height_in=3.5)
    print("problems:", r.get("problems") if isinstance(r, dict) else r)
