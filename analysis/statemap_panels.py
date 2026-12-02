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
"""Band data in the plane of hematocrit and IPS (Fig. 6B).

* IPS series: <psi> = 3 %, IPS 0/27/63/90 %; bands at 63 and 90 %.
* hematocrit series (Ref. maurer2025band): <psi> = 1/2/3/4 %, no bands at 1 %, bands at
  2-4 %, at IPS 76 % (73-80 % between the two media; error bar = this range).
* predicted onset: the measured drive does not depend on the hematocrit, so the onset is
  a horizontal band bounded by the IPS of the strongest unbanded (50 %) and the weakest
  banded (60 %) confocal condition.
"""
import os, sys
from paths import ROOT, DATA, DERIVED, OUT  # noqa: F401
import numpy as np
import matplotlib; matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
PT = fs.PT
RHO_PBS, RHO_IPS = 1.005, 1.1205                              # g/ml (run 240814)
IPS_HCT = 100 * (1.093 - RHO_PBS) / (RHO_IPS - RHO_PBS)        # 76.2
IPS_LO = 100 * (1.089 - RHO_PBS) / (RHO_IPS - RHO_PBS)         # 72.7
IPS_HI = 100 * (1.097 - RHO_PBS) / (RHO_IPS - RHO_PBS)         # 79.7
C_THIS, C_PREV = "#1f3a93", "#b22222"


def threshold(psi):
    """SCHEMATIC threshold through the plane: no bands below IPS_0 = 15 % (F_peak = 0) at any
    hematocrit, falling with hematocrit; drawn to pass between the observed outcomes
    (hematocrit series: between 1 and 2 % at IPS ~76 %; IPS series: in the predicted band
    IPS 50-60 % at 3 %).  Not a computed curve."""
    return 15.0 + 145.7 / (np.asarray(psi, float) + 0.643)


def draw(fig):
    ax = fig.add_axes([0.17, 0.17, 0.79, 0.78])
    draw_on(ax)
    return {}, {}


def draw_on(ax):
    """the content of the panel on a given axes."""
    ax.axhspan(50, 60, color="green", alpha=0.13, lw=0, zorder=0)
    ps = np.linspace(0.9, 5.0, 200)
    ax.plot(ps, threshold(ps), color="0.25", lw=1.0, ls=(0, (5, 2.5)), zorder=3)
    ax.text(0.15, 55, "predicted onset", fontsize=PT["small"], ha="left", va="center", color="#2c6b2c")
    ax.text(4.9, 97, "bands", fontsize=PT["small"], ha="right", va="top", color="0.3")
    ax.text(0.15, 35, "no bands", fontsize=PT["small"], ha="left", va="center", color="0.3")
    ax.text(4.9, threshold(4.9) - 3, "threshold", fontsize=PT["small"], ha="right", va="top", color="0.25")
    # IPS series at 3 %
    for i, b in ((0, False), (27, False), (63, True), (90, True)):
        ax.plot(3.0, i, "p", ms=5.5, mec=C_THIS, mfc=C_THIS if b else "white", mew=1.1, zorder=5)
    ax.text(3.16, 13.5, "IPS series", fontsize=PT["small"], ha="left", va="center", color=C_THIS)
    # hematocrit series of the earlier study
    for p, b in ((1, False), (2, True), (3, True), (4, True)):
        ax.errorbar(p, IPS_HCT, yerr=[[IPS_HCT - IPS_LO], [IPS_HI - IPS_HCT]], fmt="h", ms=5.5, mec=C_PREV, mfc=C_PREV if b else "white",
                    mew=1.1, ecolor=C_PREV, elinewidth=0.6, capsize=1.5, zorder=5)
    ax.text(4.9, IPS_LO - 2.0, "hematocrit series", fontsize=PT["small"], ha="right", va="top", color=C_PREV)
    ax.set_xlim(0, 5); ax.set_ylim(-5, 100)
    ax.set_xticks([0, 1, 2, 3, 4, 5]); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(r"hematocrit $\langle\psi\rangle$ (\%)"); ax.set_ylabel(r"IPS (\%)")
    return {}, {}


if __name__ == "__main__":
    fs.set_style()
    fs.build(draw, os.path.join(OUT, "figure_6_map.pdf"), print_width_in=fs.COLUMNWIDTH, height_in=2.5)
    print("IPS of the hematocrit series (run 240814): %.1f %% (%.1f-%.1f)" % (IPS_HCT, IPS_LO, IPS_HI))

